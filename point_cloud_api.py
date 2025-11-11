"""
FastAPI Router for Point Cloud Classification and Cut Section Management
"""
from fastapi import APIRouter, HTTPException, Depends, File, UploadFile, Body
from pydantic import BaseModel
from typing import List, Dict, Optional, Tuple
import numpy as np
import os
import json
from datetime import datetime

from auth_utils import get_current_user
from point_cloud_utils import (
    PointCloudData, BoundingBox, load_point_cloud_from_las,
    save_point_cloud_to_las, PointClass
)
from classification_tools import ClassificationTool, SelectionMode
from cut_section import CutSectionView

router = APIRouter()

# In-memory storage for active point cloud sessions
# In production, use Redis or database
active_sessions: Dict[str, ClassificationTool] = {}


# ==================== Pydantic Models ====================

class PointCloudUploadResponse(BaseModel):
    session_id: str
    num_points: int
    bounds: Dict
    message: str


class CutSectionRequest(BaseModel):
    session_id: str
    start_point: List[float]  # [x, y, z]
    end_point: List[float]    # [x, y, z]
    width: float
    height: Optional[float] = None


class CutSectionResponse(BaseModel):
    section_id: str
    num_points: int
    bounds: Optional[Dict]
    cut_plane: Dict
    message: str


class BoundingBoxModel(BaseModel):
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float


class ClassificationRequest(BaseModel):
    session_id: str
    section_id: Optional[str] = None  # If None, classify in main view
    selection_box: BoundingBoxModel
    new_classification: int
    selection_mode: str = "box"


class PolygonClassificationRequest(BaseModel):
    session_id: str
    section_id: Optional[str] = None
    polygon_points: List[List[float]]  # List of [x, y] points
    new_classification: int
    z_range: Optional[List[float]] = None  # [min_z, max_z]


class CircleClassificationRequest(BaseModel):
    session_id: str
    section_id: Optional[str] = None
    center: List[float]  # [x, y]
    radius: float
    new_classification: int
    z_range: Optional[List[float]] = None


class RenderDataRequest(BaseModel):
    session_id: str
    section_id: str


class UndoRedoRequest(BaseModel):
    session_id: str
    action: str  # "undo" or "redo"


class StatisticsRequest(BaseModel):
    session_id: str
    section_id: Optional[str] = None


class SavePointCloudRequest(BaseModel):
    session_id: str
    output_path: str


# ==================== Helper Functions ====================

def get_classification_tool(session_id: str) -> ClassificationTool:
    """Get classification tool for session or raise error"""
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    return active_sessions[session_id]


def bounding_box_from_model(box_model: BoundingBoxModel) -> BoundingBox:
    """Convert Pydantic model to BoundingBox"""
    return BoundingBox(
        min_x=box_model.min_x, max_x=box_model.max_x,
        min_y=box_model.min_y, max_y=box_model.max_y,
        min_z=box_model.min_z, max_z=box_model.max_z
    )


# ==================== API Endpoints ====================

@router.post("/upload", response_model=PointCloudUploadResponse)
async def upload_point_cloud(
    file: UploadFile = File(...),
    current_user: str = Depends(get_current_user)
):
    """
    Upload a point cloud file (LAS/LAZ) and create a new classification session
    """
    if not file.filename.endswith(('.las', '.laz')):
        raise HTTPException(status_code=400, detail="Only LAS/LAZ files are supported")
    
    # Save uploaded file
    upload_dir = "static/point_clouds"
    os.makedirs(upload_dir, exist_ok=True)
    
    file_path = os.path.join(upload_dir, f"{current_user}_{file.filename}")
    
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    try:
        # Load point cloud
        point_cloud = load_point_cloud_from_las(file_path)
        
        # Create classification tool
        classification_tool = ClassificationTool(point_cloud)
        
        # Generate session ID
        session_id = f"{current_user}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        active_sessions[session_id] = classification_tool
        
        return PointCloudUploadResponse(
            session_id=session_id,
            num_points=len(point_cloud.points),
            bounds=point_cloud.bounds.to_dict(),
            message="Point cloud uploaded successfully"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading point cloud: {str(e)}")


@router.post("/create-cut-section", response_model=CutSectionResponse)
async def create_cut_section(
    request: CutSectionRequest,
    current_user: str = Depends(get_current_user)
):
    """
    Create a new cut section from the point cloud
    This is called when user draws a cut line in the top view
    """
    classification_tool = get_classification_tool(request.session_id)
    
    try:
        start_point = np.array(request.start_point)
        end_point = np.array(request.end_point)
        
        cut_section = classification_tool.create_cut_section(
            start_point=start_point,
            end_point=end_point,
            width=request.width,
            height=request.height
        )
        
        return CutSectionResponse(
            section_id=cut_section.id,
            num_points=len(cut_section.points),
            bounds=cut_section.local_bounds.to_dict() if cut_section.local_bounds else None,
            cut_plane=cut_section.cut_plane.to_dict(),
            message="Cut section created successfully"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating cut section: {str(e)}")


@router.post("/classify")
async def classify_points(
    request: ClassificationRequest,
    current_user: str = Depends(get_current_user)
):
    """
    Classify points using box selection
    Works in both main view and cut section view
    
    CRITICAL: When classifying in cut section, only visible points are classified
    and the cut section view remains unchanged
    """
    classification_tool = get_classification_tool(request.session_id)
    
    try:
        selection_box = bounding_box_from_model(request.selection_box)
        
        if request.section_id:
            # Classify in cut section view
            result = classification_tool.classify_in_cut_section(
                section_id=request.section_id,
                selection_box=selection_box,
                new_classification=request.new_classification,
                selection_mode=SelectionMode(request.selection_mode)
            )
        else:
            # Classify in main view
            result = classification_tool.classify_in_main_view(
                selection_box=selection_box,
                new_classification=request.new_classification,
                selection_mode=SelectionMode(request.selection_mode)
            )
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error classifying points: {str(e)}")


@router.post("/classify-polygon")
async def classify_points_polygon(
    request: PolygonClassificationRequest,
    current_user: str = Depends(get_current_user)
):
    """
    Classify points using polygon selection
    """
    classification_tool = get_classification_tool(request.session_id)
    
    try:
        polygon_points = [(p[0], p[1]) for p in request.polygon_points]
        z_range = tuple(request.z_range) if request.z_range else None
        
        result = classification_tool.classify_by_polygon(
            section_id=request.section_id,
            polygon_points=polygon_points,
            new_classification=request.new_classification,
            z_range=z_range
        )
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error classifying points: {str(e)}")


@router.post("/classify-circle")
async def classify_points_circle(
    request: CircleClassificationRequest,
    current_user: str = Depends(get_current_user)
):
    """
    Classify points using circle selection
    """
    classification_tool = get_classification_tool(request.session_id)
    
    try:
        center = (request.center[0], request.center[1])
        z_range = tuple(request.z_range) if request.z_range else None
        
        result = classification_tool.classify_by_circle(
            section_id=request.section_id,
            center=center,
            radius=request.radius,
            new_classification=request.new_classification,
            z_range=z_range
        )
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error classifying points: {str(e)}")


@router.post("/get-section-data")
async def get_section_rendering_data(
    request: RenderDataRequest,
    current_user: str = Depends(get_current_user)
):
    """
    Get cut section data for rendering
    Returns points in local coordinate system with current classifications
    """
    classification_tool = get_classification_tool(request.session_id)
    
    try:
        data = classification_tool.cut_section_manager.get_section_data_for_rendering(
            request.section_id
        )
        return data
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting section data: {str(e)}")


@router.post("/undo-redo")
async def undo_redo_classification(
    request: UndoRedoRequest,
    current_user: str = Depends(get_current_user)
):
    """
    Undo or redo classification actions
    """
    classification_tool = get_classification_tool(request.session_id)
    
    try:
        if request.action == "undo":
            result = classification_tool.undo()
        elif request.action == "redo":
            result = classification_tool.redo()
        else:
            raise HTTPException(status_code=400, detail="Invalid action. Use 'undo' or 'redo'")
        
        if result is None:
            return {"message": f"No {request.action} available"}
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error performing {request.action}: {str(e)}")


@router.post("/statistics")
async def get_classification_statistics(
    request: StatisticsRequest,
    current_user: str = Depends(get_current_user)
):
    """
    Get classification statistics for main view or cut section
    """
    classification_tool = get_classification_tool(request.session_id)
    
    try:
        stats = classification_tool.get_classification_statistics(request.section_id)
        return stats
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting statistics: {str(e)}")


@router.get("/sessions/{session_id}/sections")
async def get_all_cut_sections(
    session_id: str,
    current_user: str = Depends(get_current_user)
):
    """
    Get all cut sections for a session
    """
    classification_tool = get_classification_tool(session_id)
    
    try:
        sections = classification_tool.cut_section_manager.get_all_sections()
        return {"sections": sections}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting sections: {str(e)}")


@router.delete("/sessions/{session_id}/sections/{section_id}")
async def delete_cut_section(
    session_id: str,
    section_id: str,
    current_user: str = Depends(get_current_user)
):
    """
    Delete a cut section
    """
    classification_tool = get_classification_tool(session_id)
    
    try:
        classification_tool.cut_section_manager.delete_section(section_id)
        return {"message": "Cut section deleted successfully"}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting section: {str(e)}")


@router.post("/save")
async def save_point_cloud(
    request: SavePointCloudRequest,
    current_user: str = Depends(get_current_user)
):
    """
    Save the classified point cloud to a LAS file
    """
    classification_tool = get_classification_tool(request.session_id)
    
    try:
        output_dir = "static/classified"
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, request.output_path)
        
        save_point_cloud_to_las(classification_tool.point_cloud, output_path)
        
        return {
            "message": "Point cloud saved successfully",
            "output_path": output_path
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving point cloud: {str(e)}")


@router.delete("/sessions/{session_id}")
async def close_session(
    session_id: str,
    current_user: str = Depends(get_current_user)
):
    """
    Close a classification session and free resources
    """
    if session_id in active_sessions:
        del active_sessions[session_id]
        return {"message": "Session closed successfully"}
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@router.get("/classification-codes")
async def get_classification_codes():
    """
    Get all available classification codes and their names
    """
    codes = []
    for code in PointClass:
        codes.append({
            "code": code.value,
            "name": code.name,
            "description": code.name.replace("_", " ").title()
        })
    
    return {"classification_codes": codes}
