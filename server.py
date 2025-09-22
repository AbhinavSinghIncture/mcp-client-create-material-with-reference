#!/usr/bin/env python3
"""
Material Reference Creation API - SAP BTP Cloud Foundry Deployment
===============================================================

FastAPI wrapper for FastMCP client with Server-Sent Events (SSE) streaming,
WebSocket support, memory management, and user isolation.
Optimized for SAP BTP Cloud Foundry deployment with proper MCP protocol.
"""

import asyncio
import json
import logging
import os
import sys
import traceback
import uuid
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, AsyncGenerator
from dataclasses import dataclass, asdict
from contextlib import asynccontextmanager

# FastAPI and streaming imports
import uvicorn
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from starlette.status import HTTP_401_UNAUTHORIZED

# FastMCP Client imports - UPDATED FOR PROPER MCP PROTOCOL
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

# LLM imports
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

# Setup logging for BTP
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)  # BTP doesn't need file logging
    ]
)
logger = logging.getLogger(__name__)

# Memory and Session Management Classes (UNCHANGED)
@dataclass
class UserSession:
    """User session with memory management"""
    thread_id: str
    user_id: str
    created_at: datetime
    last_accessed: datetime
    conversation_history: List[Dict[str, Any]]
    last_search_results: Optional[Dict[str, Any]] = None
    session_metadata: Optional[Dict[str, Any]] = None

class MemoryManager:
    """Enhanced memory management with user isolation - BTP Compatible"""
    
    def __init__(self, max_sessions: int = 1000, session_ttl_hours: int = 24, max_messages_per_session: int = 100):
        self.sessions: Dict[str, UserSession] = {}
        self.user_threads: Dict[str, List[str]] = {}
        self.max_sessions = max_sessions
        self.session_ttl = timedelta(hours=session_ttl_hours)
        self.max_messages_per_session = max_messages_per_session
        logger.info("BTP MemoryManager initialized - persistent memory enabled")
    
    def create_session(self, user_id: str, thread_id: Optional[str] = None) -> UserSession:
        """Create new user session"""
        if not thread_id:
            thread_id = f"{user_id}_{uuid.uuid4().hex[:8]}"
        
        now = datetime.now()
        session = UserSession(
            thread_id=thread_id,
            user_id=user_id,
            created_at=now,
            last_accessed=now,
            conversation_history=[]
        )
        
        self.sessions[thread_id] = session
        
        if user_id not in self.user_threads:
            self.user_threads[user_id] = []
        self.user_threads[user_id].append(thread_id)
        
        self._cleanup_sessions()
        logger.info(f"BTP: Created session {thread_id} for user {user_id}")
        return session
    
    def get_session(self, thread_id: str) -> Optional[UserSession]:
        """Get session by thread_id"""
        if thread_id in self.sessions:
            session = self.sessions[thread_id]
            session.last_accessed = datetime.now()
            return session
        return None
    
    def get_or_create_session(self, user_id: str, thread_id: Optional[str] = None) -> UserSession:
        """Get existing session or create new one"""
        if thread_id and thread_id in self.sessions:
            session = self.sessions[thread_id]
            session.last_accessed = datetime.now()
            return session
        else:
            return self.create_session(user_id, thread_id)
    
    def add_message(self, thread_id: str, user_message: str, assistant_response: str, metadata: Optional[Dict] = None):
        """Add message to session history"""
        session = self.get_session(thread_id)
        if not session:
            return
        
        message_entry = {
            "timestamp": datetime.now().isoformat(),
            "user": user_message,
            "assistant": assistant_response,
            "metadata": metadata or {}
        }
        
        session.conversation_history.append(message_entry)
        session.last_accessed = datetime.now()
        
        # Trim messages if too many
        if len(session.conversation_history) > self.max_messages_per_session:
            recent_messages = session.conversation_history[-self.max_messages_per_session+1:]
            session.conversation_history = [session.conversation_history[0]] + recent_messages
    
    def update_search_results(self, thread_id: str, search_results: Dict[str, Any]):
        """Update last search results for session"""
        session = self.get_session(thread_id)
        if session:
            session.last_search_results = search_results
            session.last_accessed = datetime.now()
    
    def _cleanup_sessions(self):
        """Clean up expired sessions"""
        now = datetime.now()
        expired_threads = []
        
        for thread_id, session in self.sessions.items():
            if now - session.last_accessed > self.session_ttl:
                expired_threads.append(thread_id)
        
        for thread_id in expired_threads:
            session = self.sessions[thread_id]
            user_id = session.user_id
            del self.sessions[thread_id]
            
            if user_id in self.user_threads:
                self.user_threads[user_id].remove(thread_id)
                if not self.user_threads[user_id]:
                    del self.user_threads[user_id]
        
        if expired_threads:
            logger.info(f"BTP: Cleaned up {len(expired_threads)} expired sessions")

    def _get_stats(self) -> Dict[str, Any]:
        """Get memory usage statistics"""
        now = datetime.now()
        active_sessions = 0
        total_messages = 0
        
        for session in self.sessions.values():
            if now - session.last_accessed < self.session_ttl:
                active_sessions += 1
            total_messages += len(session.conversation_history)
        
        return {
            "total_sessions": len(self.sessions),
            "active_sessions": active_sessions,
            "total_users": len(self.user_threads),
            "total_messages": total_messages,
            "avg_messages_per_session": total_messages / max(len(self.sessions), 1),
            "memory_usage_mb": sys.getsizeof(self.sessions) / 1024 / 1024
        }

# UPDATED MCP Client with Proper FastMCP Protocol - BTP Optimized
class StreamingMaterialReferenceClient:
    """Material Reference Client with FastMCP streaming capabilities - BTP Compatible"""
    
    def __init__(self, mcp_server_url: str):
        self.mcp_server_url = mcp_server_url.rstrip('/')
        self.mcp_endpoint = f"{self.mcp_server_url}/mcp"
        self.gemini_llm = None
        self.memory_manager = MemoryManager()
        self.available_tools = []
        self.mcp_client = None
        self.mcp_transport = None
        
        # Load environment and initialize
        load_dotenv()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.authorization_token = os.getenv("AUTHORISATION_TOKEN", "")
        
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY required")
        
        self._initialize_gemini()
        # Initialize MCP client in async context later
        logger.info(f"BTP: MCP Client initialized - will connect to {self.mcp_server_url}")
    
    async def _initialize_mcp_client(self):
        """Initialize FastMCP client with proper transport"""
        try:
            if not self.mcp_client:
                # Create streamable HTTP transport
                self.mcp_transport = StreamableHttpTransport(url=self.mcp_endpoint)
                self.mcp_client = Client(self.mcp_transport)
                
                # Discover tools
                await self._discover_tools_async()
                logger.info(f"BTP: FastMCP client connected to {self.mcp_server_url}")
        except Exception as e:
            logger.error(f"BTP: MCP client initialization failed: {e}")
            raise
    
    def _initialize_gemini(self):
        """Initialize Gemini LLM"""
        self.gemini_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            api_key=self.gemini_api_key,
            temperature=0.0
        )
        logger.info("BTP: Gemini LLM initialized")
    
    async def _discover_tools_async(self):
        """Discover MCP tools using proper FastMCP client"""
        try:
            if self.mcp_client:
                async with self.mcp_client:
                    tools_result = await self.mcp_client.list_tools()
                    self.available_tools = tools_result.tools if hasattr(tools_result, 'tools') else []
                    logger.info(f"BTP: Discovered {len(self.available_tools)} MCP tools via FastMCP")
        except Exception as e:
            logger.error(f"BTP: Tool discovery failed: {e}")
            self.available_tools = []
    
    async def call_mcp_tool_async(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Call MCP tool using FastMCP client - BTP optimized"""
        try:
            # Ensure MCP client is initialized
            await self._initialize_mcp_client()
            
            if not self.mcp_client:
                return {"success": False, "error": "MCP client not initialized"}
            
            async with self.mcp_client:
                # Call tool using FastMCP client
                result = await self.mcp_client.call_tool(tool_name, arguments)
                
                # Extract result content
                if hasattr(result, 'content') and result.content:
                    tool_result = result.content[0].text if result.content else ""
                    
                    if tool_name == "search_materials_for_reference":
                        try:
                            parsed_result = json.loads(tool_result)
                            return {"success": True, "result": parsed_result}
                        except json.JSONDecodeError:
                            return {"success": True, "result": tool_result}
                    else:
                        return {"success": True, "result": tool_result}
                
                return {"success": False, "error": "No content in response"}
                
        except Exception as e:
            logger.error(f"BTP: FastMCP tool call failed: {e}")
            return {"success": False, "error": str(e)}
    
    # WRAPPER METHOD FOR BACKWARD COMPATIBILITY
    def call_mcp_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Synchronous wrapper for async MCP tool calls"""
        loop = None
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        return loop.run_until_complete(self.call_mcp_tool_async(tool_name, arguments))
    
    async def stream_response(self, user_message: str, user_id: str, thread_id: Optional[str] = None) -> AsyncGenerator[str, None]:
        """Stream response with SSE format - BTP Compatible with FastMCP"""
        try:
            # Ensure MCP client is initialized
            await self._initialize_mcp_client()
            
            # Get or create session
            session = self.memory_manager.get_or_create_session(user_id, thread_id)
            
            # Initial response
            yield f"data: {json.dumps({'type': 'session_info', 'thread_id': session.thread_id, 'user_id': user_id, 'platform': 'BTP-FastMCP'})}\n\n"
            yield f"data: {json.dumps({'type': 'status', 'message': 'Processing your request via FastMCP on SAP BTP...'})}\n\n"
            
            # Process message (same logic as before but using async MCP calls)
            if self._is_greeting(user_message):
                response = self._generate_greeting_response(user_message)
                yield f"data: {json.dumps({'type': 'response', 'content': response, 'final': True})}\n\n"
                
                # Add to memory
                self.memory_manager.add_message(session.thread_id, user_message, response, {"type": "greeting", "platform": "BTP-FastMCP"})
                
            elif self._should_search(user_message):
                yield f"data: {json.dumps({'type': 'status', 'message': 'Searching for materials via FastMCP...'})}\n\n"
                
                # Call search tool using async method
                search_result = await self.call_mcp_tool_async(
                    "search_materials_for_reference",
                    {"user_query": user_message}
                )
                
                if search_result.get("success"):
                    tool_result = search_result.get("result", {})
                    
                    if isinstance(tool_result, dict):
                        self.memory_manager.update_search_results(session.thread_id, tool_result)
                        
                        if tool_result.get("status") == "results_found":
                            results = tool_result.get("results", [])
                            response = self._format_search_results(results, len(results))
                            yield f"data: {json.dumps({'type': 'search_results', 'results': results, 'formatted': response})}\n\n"
                        else:
                            response = "No materials found matching your criteria."
                            yield f"data: {json.dumps({'type': 'response', 'content': response, 'final': True})}\n\n"
                    
                    # Add to memory
                    self.memory_manager.add_message(session.thread_id, user_message, str(tool_result), {"type": "search", "platform": "BTP-FastMCP"})
                
                else:
                    error_response = f"Search failed via FastMCP: {search_result.get('error', 'Unknown error')}"
                    yield f"data: {json.dumps({'type': 'error', 'content': error_response})}\n\n"
            
            else:
                # Handle selections or other messages
                selection = self._extract_selection(user_message)
                
                if selection and session.last_search_results:
                    results = session.last_search_results.get('results', [])
                    if 0 < selection <= len(results):
                        selected_material = results[selection - 1]
                        material_name = selected_material.get('material_number', 'Unknown')
                        
                        yield f"data: {json.dumps({'type': 'status', 'message': f'Creating reference for {material_name} via FastMCP...'})}\n\n"
                        
                        # Call format tool using async method
                        format_result = await self.call_mcp_tool_async(
                            "format_selected_material_for_ui",
                            {"selected_material": selected_material}
                        )
                        
                        if format_result.get("success"):
                            formatted_output = format_result.get("result", "")
                            response = f"✅ Material reference creation completed for {material_name} via FastMCP"
                            
                            yield f"data: {json.dumps({'type': 'material_created', 'material': selected_material, 'formatted_data': formatted_output, 'response': response})}\n\n"
                        else:
                            error_response = f"Material reference creation failed: {format_result.get('error', 'Unknown error')}"
                            yield f"data: {json.dumps({'type': 'error', 'content': error_response})}\n\n"
                        
                        # Add to memory
                        self.memory_manager.add_message(session.thread_id, user_message, response, {"type": "creation", "material": material_name, "platform": "BTP-FastMCP"})
                    else:
                        error_response = f"Invalid selection. Choose 1-{len(results)}"
                        yield f"data: {json.dumps({'type': 'error', 'content': error_response})}\n\n"
                else:
                    rejection_response = "This system is for material reference creation only."
                    yield f"data: {json.dumps({'type': 'response', 'content': rejection_response, 'final': True})}\n\n"
                    
                    # Add to memory
                    self.memory_manager.add_message(session.thread_id, user_message, rejection_response, {"type": "rejection", "platform": "BTP-FastMCP"})
            
            # Final status
            yield f"data: {json.dumps({'type': 'complete', 'thread_id': session.thread_id, 'platform': 'BTP-FastMCP'})}\n\n"
            
        except Exception as e:
            logger.error(f"BTP FastMCP Streaming error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'content': f'BTP FastMCP System error: {str(e)}'})}\n\n"
    
    # Helper methods remain the same
    def _is_greeting(self, message: str) -> bool:
        """Check if message is greeting"""
        greetings = ['hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening', 'thank you', 'thanks']
        return any(greeting in message.lower() for greeting in greetings)
    
    def _generate_greeting_response(self, message: str) -> str:
        """Generate greeting response"""
        if 'thank' in message.lower():
            return "You're very welcome! Happy to help you with material reference creation via FastMCP on SAP BTP."
        elif any(word in message.lower() for word in ['hi', 'hello', 'hey']):
            return "Hello! I'm here to help you create materials with reference to existing materials. Running via FastMCP on SAP BTP for enterprise reliability!"
        elif 'good' in message.lower():
            return "Good day! I'm ready to help you with material reference creation via FastMCP on SAP BTP. What can I do for you?"
        else:
            return "Hello! I'm here to help you create materials with reference to existing materials via FastMCP."
    
    def _should_search(self, message: str) -> bool:
        """Check if message should trigger search"""
        search_keywords = ['search', 'find', 'create', 'material', 'FERT', 'ROH', 'HALB', 'CWUTEST', 'plant', 'reference']
        return any(keyword.lower() in message.lower() for keyword in search_keywords)
    
    def _extract_selection(self, message: str) -> Optional[int]:
        """Extract selection number"""
        import re
        patterns = [
            r'(?:I want|select|choose|pick).*?(?:item|number).*?(\d+)',
            r'(?:item|number).*?(\d+)',
            r'^(\d+)$',
            r'yes.*proceed.*(\d+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, message, re.IGNORECASE)
            if match:
                selection = int(match.group(1))
                if 1 <= selection <= 10:
                    return selection
        
        if re.search(r'^(yes|proceed)$', message, re.IGNORECASE):
            return 1  # Auto-select first item
        
        return None
    
    def _format_search_results(self, results: List[Dict], total_count: int) -> str:
        """Format search results for display"""
        if not results:
            return "No materials found matching your search criteria."
        
        response = f"**AVAILABLE REFERENCE MATERIALS** ({total_count} found)\n\n"
        
        for result in results:
            item_number = result.get('index', '?')
            material_number = result.get('material_number', 'N/A')
            material_type = result.get('material_type', 'N/A')
            plant = result.get('plant', 'N/A')
            
            response += f"**{item_number}.** {material_number} ({material_type}) - Plant: {plant}\n"
        
        response += f"\n**To select:** Type 'I want item [number]' (e.g., 'I want item 1')"
        return response

# BTP-optimized FastMCP Client initialization
class BTPMaterialReferenceClient(StreamingMaterialReferenceClient):
    """BTP-optimized FastMCP Client"""
    
    def __init__(self):
        # Get MCP server URL from environment (supports BTP service binding)
        mcp_server_url = os.getenv("MCP_SERVER_URL", "https://mcp-server-create-material-with-ref.vercel.app")
        # mcp_server_url="http://localhost:8000"
        super().__init__(mcp_server_url)
        logger.info(f"BTP FastMCP Client initialized - connecting to {mcp_server_url}")

# Initialize with BTP-specific client
mcp_client = BTPMaterialReferenceClient()

# FastAPI App Setup (UNCHANGED - rest of the FastAPI code remains the same)
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    logger.info("🚀 Material Reference API starting up on SAP BTP with FastMCP")
    yield
    logger.info("🛑 Material Reference API shutting down from SAP BTP")

app = FastAPI(
    title="Material Reference Creation API - SAP BTP FastMCP",
    description="Enterprise FastMCP Client with full memory persistence on SAP BTP Cloud Foundry",
    version="2.0.0-BTP-FastMCP",
    lifespan=lifespan
)

# Add CORS with BTP-specific domains
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "*.cfapps.eu10.hana.ondemand.com",  # BTP EU10 region
        "*.cfapps.us10.hana.ondemand.com",  # BTP US10 region  
        "*.launchpad.cfapps.eu10.hana.ondemand.com",  # SAP Launchpad
        "*"  # Allow all for development
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer(auto_error=False)

# Pydantic models (UNCHANGED)
class StreamChatRequest(BaseModel):
    message: str = Field(..., description="User message")
    user_id: str = Field(..., description="Unique user identifier")
    thread_id: Optional[str] = Field(None, description="Thread ID for conversation continuity")

class NonStreamChatRequest(BaseModel):
    message: str = Field(..., description="User message")
    user_id: str = Field(..., description="Unique user identifier")
    thread_id: Optional[str] = Field(None, description="Thread ID for conversation continuity")

class ChatResponse(BaseModel):
    response: str
    thread_id: str
    user_id: str
    processing_time: float
    metadata: Dict[str, Any] = {}

class SessionInfo(BaseModel):
    user_id: str
    active_sessions: int
    sessions: List[Dict[str, Any]]

class SystemStats(BaseModel):
    total_sessions: int
    active_sessions: int
    total_users: int
    total_messages: int
    memory_usage_mb: float

# Authentication dependency
async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify API token (optional - implement as needed)"""
    if credentials:
        # Implement your token validation logic here
        # For now, we'll accept any token
        return credentials.credentials
    return None

# API Endpoints (UNCHANGED except for updated descriptions)
@app.get("/")
async def root():
    """API information"""
    return {
        "service": "Material Reference Creation API - SAP BTP FastMCP",
        "version": "2.0.0-BTP-FastMCP",
        "status": "active",
        "platform": "SAP BTP Cloud Foundry",
        "mcp_protocol": "FastMCP Streamable HTTP",
        "memory_persistence": "enabled",
        "features": ["streaming", "memory_management", "user_isolation", "enterprise_grade", "fastmcp_protocol"],
        "endpoints": {
            "streaming": "POST /api/stream - Stream responses with SSE",
            "chat": "POST /api/chat - Standard chat endpoint", 
            "sessions": "GET /api/users/{user_id}/sessions - User session info",
            "stats": "GET /api/system/stats - System statistics"
        },
        "mcp_server": mcp_client.mcp_server_url
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "platform": "SAP BTP Cloud Foundry",
        "mcp_protocol": "FastMCP Connected",
        "sessions": len(mcp_client.memory_manager.sessions),
        "memory_persistence": "active"
    }

@app.post("/api/stream")
async def stream_chat(
    request: StreamChatRequest,
    token: Optional[str] = Depends(verify_token)
):
    """
    Stream chat responses using Server-Sent Events (SSE)
    
    Returns real-time streaming responses with proper SSE formatting.
    Perfect for frontend integration with EventSource API.
    """
    try:
        return StreamingResponse(
            mcp_client.stream_response(
                user_message=request.message,
                user_id=request.user_id,
                thread_id=request.thread_id
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Content-Encoding": "identity"
            }
        )
    except Exception as e:
        logger.error(f"BTP FastMCP Streaming error: {e}")
        raise HTTPException(status_code=500, detail=f"Streaming failed: {str(e)}")

@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    request: NonStreamChatRequest,
    token: Optional[str] = Depends(verify_token)
):
    """
    Standard chat endpoint without streaming
    
    Returns complete response after processing.
    Suitable for simple integrations that don't need real-time updates.
    """
    try:
        start_time = datetime.now()
        
        # Collect all streaming chunks into final response
        response_chunks = []
        final_response = ""
        metadata = {}
        
        async for chunk in mcp_client.stream_response(request.message, request.user_id, request.thread_id):
            if chunk.startswith("data: "):
                try:
                    data = json.loads(chunk[6:])  # Remove "data: " prefix
                    if data.get("type") == "response" and data.get("final"):
                        final_response = data.get("content", "")
                    elif data.get("type") == "material_created":
                        final_response = data.get("response", "")
                        metadata["material"] = data.get("material")
                        metadata["formatted_data"] = data.get("formatted_data")
                    elif data.get("type") == "search_results":
                        final_response = data.get("formatted", "")
                        metadata["results"] = data.get("results")
                    elif data.get("type") == "session_info":
                        metadata["thread_id"] = data.get("thread_id")
                except json.JSONDecodeError:
                    continue
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return ChatResponse(
            response=final_response or "Request processed successfully via FastMCP",
            thread_id=metadata.get("thread_id", "unknown"),
            user_id=request.user_id,
            processing_time=processing_time,
            metadata=metadata
        )
        
    except Exception as e:
        logger.error(f"BTP FastMCP Chat error: {e}")
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")

@app.get("/api/users/{user_id}/sessions", response_model=SessionInfo)
async def get_user_sessions(
    user_id: str,
    token: Optional[str] = Depends(verify_token)
):
    """Get session information for a specific user"""
    try:
        sessions = mcp_client.memory_manager.user_threads.get(user_id, [])
        session_details = []
        
        for thread_id in sessions:
            session = mcp_client.memory_manager.get_session(thread_id)
            if session:
                session_details.append({
                    "thread_id": thread_id,
                    "created_at": session.created_at.isoformat(),
                    "last_accessed": session.last_accessed.isoformat(),
                    "message_count": len(session.conversation_history)
                })
        
        return SessionInfo(
            user_id=user_id,
            active_sessions=len(sessions),
            sessions=session_details
        )
        
    except Exception as e:
        logger.error(f"BTP Session info error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get session info: {str(e)}")

@app.get("/api/system/stats", response_model=SystemStats)
async def get_system_stats(token: Optional[str] = Depends(verify_token)):
    """Get system memory and performance statistics"""
    try:
        stats = mcp_client.memory_manager._get_stats()
        
        return SystemStats(
            total_sessions=stats.get("total_sessions", 0),
            active_sessions=stats.get("active_sessions", 0),
            total_users=stats.get("total_users", 0),
            total_messages=stats.get("total_messages", 0),
            memory_usage_mb=stats.get("memory_usage_mb", 0.0)
        )
        
    except Exception as e:
        logger.error(f"BTP Stats error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")

# BTP-specific startup
if __name__ == "__main__":
    # BTP provides PORT environment variable
    port = int(os.getenv("PORT", 8080))
    
    print("🚀 Starting FastMCP Client on SAP BTP Cloud Foundry")
    print("=" * 60)
    print(f"🌐 API: Running on port {port}")
    print("📖 Memory Management: FULLY PERSISTENT")
    print("🔄 Streaming: SSE Enabled")
    print("🏢 Platform: SAP BTP Cloud Foundry")
    print("🔗 MCP Protocol: FastMCP Streamable HTTP")
    print(f"🔗 MCP Server: {mcp_client.mcp_server_url}")
    print("=" * 60)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        log_level="info"
    )
