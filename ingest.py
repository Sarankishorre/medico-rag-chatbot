import os
import time
import logging
from tqdm import tqdm
from datetime import datetime
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
DATA_DIR = "data"
DB_FAISS_PATH = "vectorstore/db_faiss"

# Create vector store directory if it doesn't exist
os.makedirs(os.path.dirname(DB_FAISS_PATH), exist_ok=True)

# Load documents
documents = []

def get_pdf_files(directory):
    """Get all PDF files recursively from directory with detailed logging."""
    logger.info(f"Scanning for PDFs in: {os.path.abspath(directory)}")
    if not os.path.exists(directory):
        logger.error(f"Directory does not exist: {directory}")
        return []
        
    pdf_files = []
    try:
        for root, _, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(".pdf"):
                    full_path = os.path.join(root, file)
                    pdf_files.append(full_path)
                    logger.debug(f"Found PDF: {full_path}")
    except Exception as e:
        logger.error(f"Error scanning for PDFs: {str(e)}")
        
    return pdf_files

def process_pdf(pdf_file):
    """Process a single PDF file with detailed error handling."""
    try:
        logger.info(f"Loading PDF: {os.path.basename(pdf_file)}")
        start = time.time()
        loader = PyPDFLoader(pdf_file)
        pages = loader.load()
        logger.info(f"  Loaded {len(pages)} pages in {time.time() - start:.1f}s")
        return pages
    except Exception as e:
        logger.error(f"  Error loading {os.path.basename(pdf_file)}: {str(e)}")
        return []

# Main execution
logger.info("Starting PDF processing")
logger.info(f"Working directory: {os.getcwd()}")
logger.info(f"Data directory: {os.path.abspath(DATA_DIR)}")

# Get and verify PDF files
pdf_files = get_pdf_files(DATA_DIR)
if not pdf_files:
    logger.error("No PDF files found. Please check the data directory.")
    exit(1)

logger.info(f"Found {len(pdf_files)} PDF files to process")

# Process PDFs with detailed progress
documents = []
start_time = time.time()

# Process each PDF individually with progress
for i, pdf_file in enumerate(pdf_files, 1):
    logger.info(f"\nProcessing file {i}/{len(pdf_files)}: {os.path.basename(pdf_file)}")
    pages = process_pdf(pdf_file)
    if pages:
        documents.extend(pages)
        logger.info(f"  Total pages processed: {len(documents)}")
    else:
        logger.warning(f"  No pages loaded from {os.path.basename(pdf_file)}")

if not documents:
    logger.error("No valid PDF pages could be loaded.")
    exit(1)

# Calculate loading statistics
load_time = time.time() - start_time
logger.info(f"\nSuccessfully loaded {len(documents)} pages from {len(pdf_files)} files in {load_time:.1f} seconds")

# Split documents into chunks
logger.info("\nSplitting documents into chunks...")
start_chunk = time.time()

try:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    logger.info(f"Split {len(documents)} pages into {len(chunks)} chunks in {time.time() - start_chunk:.1f}s")
except Exception as e:
    logger.error(f"Error during text splitting: {str(e)}")
    raise

# Create embeddings
logger.info("\nLoading embeddings model...")
start_embed = time.time()

try:
    logger.info("Initializing HuggingFace embeddings (this may take a few minutes for the first time)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},  # Change to "cuda" if you have a GPU
        encode_kwargs={"normalize_embeddings": True}
    )
    logger.info("Embeddings model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load embeddings model: {str(e)}")
    raise

# Create and save FAISS index
logger.info("\nCreating vector store...")
start_faiss = time.time()

try:
    logger.info(f"Creating FAISS index for {len(chunks)} chunks...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # Save the index
    output_dir = "faiss_index"
    logger.info(f"Saving index to {os.path.abspath(output_dir)}...")
    vectorstore.save_local(output_dir)
    
    # Calculate and log timing
    faiss_time = time.time() - start_faiss
    total_time = time.time() - start_time
    
    logger.info("\nVector store creation complete!")
    logger.info(f"   Total time: {total_time:.1f} seconds")
    logger.info(f"   PDF Loading: {load_time:.1f}s")
    logger.info(f"   Text Splitting: {time.time() - start_chunk - load_time:.1f}s")
    logger.info(f"   Embedding Generation: {time.time() - start_embed - faiss_time:.1f}s")
    logger.info(f"   FAISS Index Creation: {faiss_time:.1f}s")
    logger.info(f"\nMedical knowledge base successfully saved to: {os.path.abspath(output_dir)}")
    
except Exception as e:
    logger.error(f"Error creating vector store: {str(e)}")
    raise