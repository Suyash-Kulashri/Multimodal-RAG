"""
Multimodal Embedder using CLIP for text and image embeddings
"""

import torch
import clip
from PIL import Image
import base64
import io
from typing import List, Union, Optional
import numpy as np


class MultimodalEmbedder:
    """CLIP-based embedder for text and images"""
    
    def __init__(self, model_name: str = "ViT-B/32", device: Optional[str] = None):
        """
        Initialize CLIP model
        
        Args:
            model_name: CLIP model name (ViT-B/32, ViT-L/14, etc.)
            device: Device to run on ('cuda', 'cpu', or None for auto)
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"Loading CLIP model {model_name} on {self.device}...")
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()
        
        # Get embedding dimension by testing with a dummy input
        with torch.no_grad():
            dummy_text = clip.tokenize(["test"]).to(self.device)
            dummy_features = self.model.encode_text(dummy_text)
            self.embedding_dim = dummy_features.shape[1]
        
        print(f"CLIP model loaded. Embedding dimension: {self.embedding_dim}")
    
    def embed_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for text
        
        Args:
            text: Single text string or list of texts
            
        Returns:
            numpy array of embeddings
        """
        if isinstance(text, str):
            text = [text]
        
        with torch.no_grad():
            text_tokens = clip.tokenize(text, truncate=True).to(self.device)
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features.cpu().numpy()
    
    def embed_image(self, image: Union[Image.Image, str, bytes]) -> np.ndarray:
        """
        Generate embeddings for image
        
        Args:
            image: PIL Image, base64 string, or image bytes
            
        Returns:
            numpy array of embedding
        """
        # Convert input to PIL Image
        if isinstance(image, str):
            # Assume base64 string
            image_bytes = base64.b64decode(image)
            image = Image.open(io.BytesIO(image_bytes))
        elif isinstance(image, bytes):
            image = Image.open(io.BytesIO(image))
        elif not isinstance(image, Image.Image):
            raise ValueError("Image must be PIL Image, base64 string, or bytes")
        
        # Preprocess and encode
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            image_features = self.model.encode_image(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()
    
    def embed_images(self, images: List[Union[Image.Image, str, bytes]]) -> np.ndarray:
        """
        Generate embeddings for multiple images
        
        Args:
            images: List of PIL Images, base64 strings, or image bytes
            
        Returns:
            numpy array of embeddings
        """
        # Convert all to PIL Images
        pil_images = []
        for img in images:
            if isinstance(img, str):
                image_bytes = base64.b64decode(img)
                pil_images.append(Image.open(io.BytesIO(image_bytes)))
            elif isinstance(img, bytes):
                pil_images.append(Image.open(io.BytesIO(img)))
            elif isinstance(img, Image.Image):
                pil_images.append(img)
            else:
                raise ValueError("All images must be PIL Image, base64 string, or bytes")
        
        # Preprocess all images
        image_tensors = torch.stack([
            self.preprocess(img) for img in pil_images
        ]).to(self.device)
        
        with torch.no_grad():
            image_features = self.model.encode_image(image_tensors)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()
    
    def get_embedding_dim(self) -> int:
        """Get the dimension of embeddings"""
        return self.embedding_dim
    
    def compute_similarity(self, query_embedding: np.ndarray, 
                          candidate_embeddings: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query and candidates
        
        Args:
            query_embedding: Query embedding vector
            candidate_embeddings: Array of candidate embeddings
            
        Returns:
            Array of similarity scores
        """
        # Normalize embeddings
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        candidates_norm = candidate_embeddings / np.linalg.norm(
            candidate_embeddings, axis=1, keepdims=True
        )
        
        # Compute cosine similarity
        similarities = np.dot(candidates_norm, query_norm.T).flatten()
        return similarities

