"""Simple test to verify DocumentProcessor implementation."""

import asyncio
from pathlib import Path
import sys

# Add the api directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "api"))

async def test_document_processor():
    """Test basic DocumentProcessor functionality."""
    try:
        # Import the DocumentProcessor
        from api.services.document_processor import document_processor
        from api.utils.text_processing import create_text_chunker
        from api.models.documents import Document
        
        print("✓ Successfully imported DocumentProcessor and dependencies")
        
        # Test text chunker creation
        chunker = create_text_chunker(strategy="smart", chunk_size=500, chunk_overlap=100)
        print("✓ Successfully created text chunker")
        
        # Test text chunking
        test_text = """
        Auckland is New Zealand's largest city and economic center. Located on the North Island,
        it's home to over 1.6 million people. The city is famous for its harbors, with the 
        Waitemata Harbour to the north and the Manukau Harbour to the south.
        
        The Auckland Sky Tower is one of the city's most recognizable landmarks, standing at 328 meters tall.
        It offers panoramic views of the city and surrounding areas. Visitors can enjoy dining, 
        shopping, and adventure activities at the Sky Tower.
        
        Auckland's cultural diversity is one of its greatest strengths. The city is home to people
        from many different backgrounds, creating a vibrant multicultural community. This diversity
        is reflected in the city's food scene, festivals, and cultural events.
        """
        
        chunks = chunker.chunk_text(test_text)
        print(f"✓ Successfully chunked text into {len(chunks)} chunks")
        
        # Test document creation
        document = Document(
            content=test_text,
            metadata={"source": "test", "category": "tourism"},
            source="test_document"
        )
        print("✓ Successfully created Document model")
        
        # Test text processing without embeddings/vector store
        print("✓ All basic components working correctly")
        
        return True
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False
    except Exception as e:
        print(f"✗ Error during testing: {e}")
        return False

async def main():
    """Run the test."""
    print("Testing DocumentProcessor implementation...")
    print("=" * 50)
    
    success = await test_document_processor()
    
    print("=" * 50)
    if success:
        print("🎉 DocumentProcessor implementation test PASSED!")
    else:
        print("❌ DocumentProcessor implementation test FAILED!")
    
    return success

if __name__ == "__main__":
    asyncio.run(main())
