#!/usr/bin/env python3
"""
Simple AI Video Generator
"""

import os
import uuid
import logging
import asyncio
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

# AI model imports
try:
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
    from PIL import Image
    import numpy as np
    import cv2
    AI_AVAILABLE = True
except ImportError as e:
    print(f"Warning: AI dependencies not available: {e}")
    AI_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="AI Video Generator",
    description="Generate videos from text prompts using local AI models",
    version="1.0.0"
)

# Data models
class VideoRequest(BaseModel):
    prompt: str = Field(..., description="Video description", example="A cat chasing a butterfly in a magical garden")
    style: str = Field(..., description="Visual style", example="animated")
    duration: int = Field(15, description="Video duration in seconds", example=15)
    quality: str = Field("high", description="Video quality", example="high")

class VideoResponse(BaseModel):
    video_id: str
    status: str
    message: str
    created_at: str

# Global storage for video status and loaded models
video_status = {}
loaded_models = {}

# Model configuration
MODEL_CONFIGS = {
    "juggernautxl": {
        "file": "juggernautXL_juggXIByRundiffusion.safetensors",
        "type": "stable_diffusion_xl",
        "style": "realistic"
    },
    "toonyou": {
        "file": "toonyou_beta6.safetensors", 
        "type": "stable_diffusion",
        "style": "animated"
    },
    "realistic_vision": {
        "file": "realisticVisionV60B1_v51HyperVAE.safetensors",
        "type": "stable_diffusion", 
        "style": "realistic"
    },
    "dream_shaper": {
        "file": "dreamshaper_8.safetensors",
        "type": "stable_diffusion",
        "style": "artistic"
    },
    "delytielite": {
        "file": "delyrielate_v30.safetensors",
        "type": "stable_diffusion",
        "style": "drama"
    }
}

def get_available_models() -> List[str]:
    """Get list of available models"""
    base_dir = Path("base")
    if not base_dir.exists():
        return []
    
    available = []
    for model_id, config in MODEL_CONFIGS.items():
        model_file = base_dir / config["file"]
        if model_file.exists():
            available.append(model_id)
    
    return available

def select_model_for_style(style: str) -> str:
    """Select appropriate model for the given style"""
    # Use juggernautxl for all styles
    return "juggernautxl"

def load_model(model_id: str) -> bool:
    """Load a specific model"""
    if not AI_AVAILABLE:
        logger.warning("AI dependencies not available")
        return False
    
    if model_id in loaded_models:
        return True
    
    try:
        config = MODEL_CONFIGS.get(model_id)
        if not config:
            logger.error(f"Unknown model: {model_id}")
            return False
        
        model_path = Path("base") / config["file"]
        if not model_path.exists():
            logger.error(f"Model file not found: {model_path}")
            return False
        
        logger.info(f"Loading model: {model_id} from {model_path}")
        
        # Load model based on type
        if config["type"] == "stable_diffusion_xl":
            model = StableDiffusionXLPipeline.from_single_file(
                str(model_path),
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                use_safetensors=True
            )
        else:
            model = StableDiffusionPipeline.from_single_file(
                str(model_path),
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                use_safetensors=True
            )
        
        # Move to device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        
        loaded_models[model_id] = model
        logger.info(f"Successfully loaded model: {model_id}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to load model {model_id}: {e}")
        return False

async def generate_image(model_id: str, prompt: str) -> Optional[str]:
    """Generate a single image using the specified model"""
    if not AI_AVAILABLE:
        return None
    
    if model_id not in loaded_models:
        if not load_model(model_id):
            return None
    
    try:
        model = loaded_models[model_id]
        
        # Enhance prompt with anatomical guidance
        enhanced_prompt = f"{prompt}, perfect anatomy, correct proportions, detailed hands and feet, proper limbs, high quality, detailed"
        
        # Negative prompt to avoid common AI art issues
        negative_prompt = "mutilated, deformed, extra limbs, missing limbs, floating limbs, disconnected limbs, malformed hands, malformed feet, extra fingers, missing fingers, extra toes, missing toes, mutated hands and feet, out of frame, blur, watermark, text, grainy, extra limbs, disfigured, poorly drawn face, poorly drawn hands, missing limbs, fused fingers, too many fingers, long neck, cross-eyed, mutated hands and feet, out of frame, blur, watermark, text, grainy, extra limbs, disfigured, poorly drawn face, poorly drawn hands, missing limbs, fused fingers, too many fingers, long neck, cross-eyed"
        
        # Generate image
        with torch.no_grad():
            result = model(
                prompt=enhanced_prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=20,
                guidance_scale=7.5
            )
        
        # Save image
        image = result.images[0]
        
        # Create output directory
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)
        
        # Save image
        filename = f"generated_{uuid.uuid4().hex[:8]}.png"
        output_path = output_dir / filename
        image.save(output_path)
        
        logger.info(f"Generated image: {output_path}")
        return str(output_path)
        
    except Exception as e:
        logger.error(f"Failed to generate image: {e}")
        return None

async def create_video_from_images(image_paths: List[str], video_id: str, duration: int = 15, fps: int = 30) -> Optional[str]:
    """Create a video from a list of image paths with specified duration"""
    if not AI_AVAILABLE or not image_paths:
        return None
    
    try:
        # Read first image to get dimensions
        first_image = cv2.imread(image_paths[0])
        if first_image is None:
            logger.error(f"Could not read first image: {image_paths[0]}")
            return None
        
        height, width, _ = first_image.shape
        
        # Create output directory
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)
        
        # Video output path
        video_path = output_dir / f"video_{video_id}.mp4"
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
        
        # Calculate total frames needed for the specified duration
        total_frames = duration * fps
        
        # Calculate frames per image to distribute evenly
        frames_per_image = max(1, total_frames // len(image_paths))
        
        logger.info(f"Creating {duration}s video with {total_frames} frames, {len(image_paths)} images, {frames_per_image} frames per image")
        
        # Create smooth transitions between images
        for i, image_path in enumerate(image_paths):
            img = cv2.imread(image_path)
            if img is not None:
                # Resize to match first image
                img = cv2.resize(img, (width, height))
                
                # Add frame multiple times for smooth video
                for _ in range(frames_per_image):
                    video_writer.write(img)
        
        video_writer.release()
        logger.info(f"Created video: {video_path}")
        return str(video_path)
        
    except Exception as e:
        logger.error(f"Failed to create video: {e}")
        return None

@app.get("/")
async def root():
    return {"message": "AI Video Generator API"}

@app.get("/health")
async def health_check():
    models = get_available_models()
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "available_models": models,
        "total_models": len(models)
    }

@app.get("/models")
async def list_models():
    """List available models"""
    models = get_available_models()
    return {
        "models": models,
        "count": len(models)
    }

@app.post("/generate", response_model=VideoResponse)
async def generate_video(request: VideoRequest):
    """Generate video from prompt"""
    video_id = f"vid_{uuid.uuid4().hex[:8]}"
    
    # Initialize video status
    video_status[video_id] = {
        "status": "processing",
        "message": "Starting video generation...",
        "created_at": datetime.utcnow().isoformat(),
        "images": []
    }
    
    try:
        # Select appropriate model
        model_id = select_model_for_style(request.style)
        available_models = get_available_models()
        
        if model_id not in available_models:
            # Fallback to first available model
            if available_models:
                model_id = available_models[0]
            else:
                raise HTTPException(status_code=500, detail="No models available")
        
        logger.info(f"Selected model: {model_id} for style: {request.style}")
        
        # Update status
        video_status[video_id]["message"] = f"Using model: {model_id}"
        
        # Generate multiple images for video with variations
        num_frames = min(request.duration, 3)  # Reduced from 10 to 3 frames for faster generation
        generated_images = []
        base_prompt = request.prompt
        
        for i in range(num_frames):
            # Update status
            video_status[video_id]["message"] = f"Generating frame {i+1}/{num_frames}"
            
            # Create slight variations in prompt for different frames with anatomical guidance
            if i == 0:
                # First frame - use original prompt with anatomical guidance
                frame_prompt = f"{base_prompt}, perfect anatomy, correct proportions"
            elif i == num_frames - 1:
                # Last frame - add conclusion with anatomical guidance
                frame_prompt = f"{base_prompt}, final scene, dramatic lighting, perfect anatomy, correct proportions"
            else:
                # Middle frames - add progression with anatomical guidance
                progress_words = ["beginning", "developing", "continuing", "building", "progressing"]
                frame_prompt = f"{base_prompt}, {progress_words[i % len(progress_words)]} scene, perfect anatomy, correct proportions"
            
            # Generate image with variations
            image_path = await generate_image(model_id, frame_prompt)
            if image_path:
                generated_images.append(image_path)
                video_status[video_id]["images"].append(image_path)
                logger.info(f"Generated frame {i+1}: {image_path}")
            else:
                logger.warning(f"Failed to generate frame {i+1}")
        
        # Update final status
        if generated_images:
            # Create video from images with specified duration
            video_path = await create_video_from_images(generated_images, video_id, duration=request.duration, fps=30)
            if video_path:
                video_status[video_id]["status"] = "completed"
                video_status[video_id]["message"] = f"Generated {request.duration}s video with {len(generated_images)} frames using {model_id}"
                video_status[video_id]["video_path"] = video_path
            else:
                video_status[video_id]["status"] = "completed"
                video_status[video_id]["message"] = f"Generated {len(generated_images)} images using {model_id} (video creation failed)"
        else:
            video_status[video_id]["status"] = "failed"
            video_status[video_id]["message"] = "Failed to generate any images"
        
        return VideoResponse(
            video_id=video_id,
            status="processing",
            message="Video generation started",
            created_at=video_status[video_id]["created_at"]
        )
        
    except Exception as e:
        video_status[video_id]["status"] = "failed"
        video_status[video_id]["message"] = f"Error: {str(e)}"
        logger.error(f"Video generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status/{video_id}")
async def get_video_status(video_id: str):
    """Get video generation status"""
    if video_id not in video_status:
        raise HTTPException(status_code=404, detail="Video not found")
    
    return video_status[video_id]

@app.post("/test-video")
async def test_video_creation():
    """Test endpoint to create video from existing images"""
    try:
        # Get all PNG images from output folder
        output_dir = Path("output")
        image_files = list(output_dir.glob("*.png"))
        
        if not image_files:
            raise HTTPException(status_code=404, detail="No images found in output folder")
        
        # Sort by creation time and take first 3
        image_files.sort(key=lambda x: x.stat().st_ctime)
        image_files = image_files[:3]
        
        # Create video
        video_path = await create_video_from_images([str(f) for f in image_files], "test_video", duration=15, fps=30)
        
        if video_path:
            return {
                "status": "success",
                "message": f"Created video from {len(image_files)} images",
                "video_path": video_path,
                "images_used": [f.name for f in image_files]
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to create video")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    print("🚀 Starting AI Video Generator...")
    print("📖 API Documentation: http://localhost:8000/docs")
    print("🏥 Health Check: http://localhost:8000/health")
    
    # Check for models
    models = get_available_models()
    print(f"📦 Found {len(models)} models: {models}")
    
    uvicorn.run(app, host="0.0.0.0", port=8000) 