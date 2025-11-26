"""
Streamlit UI for Multimodal RAG Application
"""

import streamlit as st
from main import get_rag_service
import base64
import io
from PIL import Image
import pandas as pd
import json


# Page configuration
st.set_page_config(
    page_title="Multimodal RAG System",
    page_icon="🔍",
    layout="wide"
)

# Initialize session state
if 'rag_service' not in st.session_state:
    st.session_state.rag_service = get_rag_service()

if 'ingested_urls' not in st.session_state:
    st.session_state.ingested_urls = []

# Chat memory
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'conversation_messages' not in st.session_state:
    st.session_state.conversation_messages = []


def display_image_from_base64(base64_str: str, caption: str = ""):
    """Display image from base64 string"""
    try:
        image_bytes = base64.b64decode(base64_str)
        image = Image.open(io.BytesIO(image_bytes))
        st.image(image, caption=caption, use_container_width=True)
    except Exception as e:
        st.error(f"Error displaying image: {str(e)}")


def display_table_content(table_content: dict):
    """Display table content"""
    try:
        if 'dataframe_json' in table_content:
            df = pd.DataFrame(table_content['dataframe_json'])
            st.dataframe(df, use_container_width=True)
        elif 'rows' in table_content and 'headers' in table_content:
            df = pd.DataFrame(
                table_content['rows'],
                columns=table_content['headers']
            )
            st.dataframe(df, use_container_width=True)
        else:
            st.json(table_content)
    except Exception as e:
        st.error(f"Error displaying table: {str(e)}")
        st.json(table_content)


def main():
    st.title("🔍 Multimodal RAG System")
    st.markdown("**Retrieve information from technical documents with text, tables, and images**")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Choose a page",
        ["Chat with Documents", "Ingest Documents", "Query Documents", "System Stats"]
    )
    
    # Chat page
    if page == "Chat with Documents":
        st.header("💬 Chat with Your Documents")
        st.markdown("Ask questions about your ingested documents. The AI will use the retrieved context to answer.")
        
        # Chat settings
        with st.expander("⚙️ Chat Settings"):
            col1, col2, col3 = st.columns(3)
            with col1:
                top_k_text = st.number_input("Text Results", min_value=1, max_value=10, value=5)
            with col2:
                top_k_table = st.number_input("Table Results", min_value=1, max_value=10, value=3)
            with col3:
                top_k_image = st.number_input("Image Results", min_value=1, max_value=10, value=2)
            
            source_filter = st.selectbox(
                "Source URL Filter",
                ["All"] + st.session_state.ingested_urls,
                index=0
            )
            
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.session_state.conversation_messages = []
                st.rerun()
        
        # Display chat history
        chat_container = st.container()
        with chat_container:
            for chat in st.session_state.chat_history:
                if chat['role'] == 'user':
                    with st.chat_message("user"):
                        st.write(chat['content'])
                else:
                    with st.chat_message("assistant"):
                        # Render markdown to make links clickable
                        st.markdown(chat['content'])
                        
                        # Display tables if any
                        if 'tables' in chat and chat['tables']:
                            st.markdown("**📊 Relevant Tables:**")
                            for idx, table in enumerate(chat['tables'], 1):
                                with st.expander(f"Table {idx}"):
                                    display_table_content(table)
                        
                        # Display images if any
                        if 'images' in chat and chat['images']:
                            st.markdown("**🖼️ Relevant Images:**")
                            for idx, img_data in enumerate(chat['images'], 1):
                                img_base64 = img_data.get('image_base64', '')
                                if img_base64:
                                    with st.expander(f"Image {idx}"):
                                        display_image_from_base64(
                                            img_base64,
                                            f"Image {idx} from documents"
                                        )
                        
                        # Show sources
                        if 'sources' in chat and chat['sources']:
                            with st.expander("📚 Sources"):
                                for source in chat['sources']:
                                    st.write(f"- {source}")
        
        # Chat input
        user_query = st.chat_input("Ask a question about your documents...")
        
        if user_query:
            # Add user message to chat history (only if not already added)
            if not st.session_state.chat_history or st.session_state.chat_history[-1]['content'] != user_query:
                st.session_state.chat_history.append({
                    'role': 'user',
                    'content': user_query
                })
                
                # Add to conversation messages for LLM
                st.session_state.conversation_messages.append({
                    'role': 'user',
                    'content': user_query
                })
                
                # Generate response
                with st.spinner("Searching documents and generating response..."):
                    try:
                        source_url = None if source_filter == "All" else source_filter
                        
                        # Query with LLM (pass conversation history excluding current message)
                        conversation_for_llm = [
                            msg for msg in st.session_state.conversation_messages[:-1]
                            if msg['role'] in ['user', 'assistant']
                        ]
                        
                        response_data = st.session_state.rag_service.query_with_llm(
                            query_text=user_query,
                            conversation_history=conversation_for_llm,
                            top_k_text=top_k_text,
                            top_k_table=top_k_table,
                            top_k_image=top_k_image,
                            source_url=source_url
                        )
                        
                        # Collect sources
                        sources = set()
                        for result_list in [response_data.get('text_results', []),
                                          response_data.get('table_results', []),
                                          response_data.get('image_results', [])]:
                            for result in result_list:
                                source = result.get('source_url', 'Unknown')
                                page = result.get('page', 0)
                                sources.add(f"{source} (Page {page})")
                        
                        # Save assistant response to chat history
                        st.session_state.chat_history.append({
                            'role': 'assistant',
                            'content': response_data['response'],
                            'tables': response_data['tables'],
                            'images': response_data['images'],
                            'sources': list(sources)
                        })
                        
                        # Add assistant response to conversation messages
                        st.session_state.conversation_messages.append({
                            'role': 'assistant',
                            'content': response_data['response']
                        })
                        
                        st.rerun()
                        
                    except Exception as e:
                        error_msg = f"Error: {str(e)}"
                        st.error(error_msg)
                        st.session_state.chat_history.append({
                            'role': 'assistant',
                            'content': error_msg
                        })
                        st.session_state.conversation_messages.append({
                            'role': 'assistant',
                            'content': error_msg
                        })
                        st.rerun()
    
    
    if page == "Ingest Documents":
        st.header("📥 Ingest PDF Documents")
        st.markdown("Enter URLs of PDF documents to process and store in the vector database")
        
        # URL input
        url_input = st.text_area(
            "Enter PDF URLs (one per line)",
            height=150,
            help="Enter one URL per line"
        )
        
        if st.button("Process and Ingest", type="primary"):
            if url_input.strip():
                urls = [url.strip() for url in url_input.split('\n') if url.strip()]
                
                with st.spinner(f"Processing {len(urls)} URL(s)..."):
                    try:
                        results = st.session_state.rag_service.ingest_urls(urls)
                        
                        # Display results
                        st.success(f"Processing complete!")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Successful", len(results['successful']))
                        with col2:
                            st.metric("Total Vectors", results['total_vectors'])
                        
                        # Show successful ingestions
                        if results['successful']:
                            st.subheader("✅ Successfully Ingested")
                            for success in results['successful']:
                                with st.expander(f"📄 {success['url']}"):
                                    st.write(f"**Vectors inserted:** {success['vectors_inserted']}")
                                    st.write(f"**Text chunks:** {success['text_chunks']}")
                                    st.write(f"**Table chunks:** {success['table_chunks']}")
                                    st.write(f"**Image chunks:** {success['image_chunks']}")
                                
                                if success['url'] not in st.session_state.ingested_urls:
                                    st.session_state.ingested_urls.append(success['url'])
                        
                        # Show failures
                        if results['failed']:
                            st.subheader("❌ Failed Ingestions")
                            for failure in results['failed']:
                                st.error(f"**{failure['url']}**: {failure['error']}")
                    except Exception as e:
                        st.error(f"Error during ingestion: {str(e)}")
            else:
                st.warning("Please enter at least one URL")
        
        # Show previously ingested URLs
        if st.session_state.ingested_urls:
            st.subheader("📋 Previously Ingested URLs")
            for url in st.session_state.ingested_urls:
                st.text(url)
                if st.button(f"Delete {url[:50]}...", key=f"delete_{url}"):
                    try:
                        st.session_state.rag_service.delete_source(url)
                        st.session_state.ingested_urls.remove(url)
                        st.success(f"Deleted vectors from {url}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error deleting: {str(e)}")
    
    elif page == "Query Documents":
        st.header("🔎 Query Documents")
        st.markdown("Search through ingested documents using natural language queries")
        
        # Query input
        query = st.text_input(
            "Enter your query",
            placeholder="e.g., What are the performance specifications?",
            help="Ask questions about the documents you've ingested"
        )
        
        # Query options
        col1, col2, col3 = st.columns(3)
        with col1:
            top_k = st.number_input("Top K Results", min_value=1, max_value=50, value=10)
        with col2:
            content_type_filter = st.multiselect(
                "Content Types",
                ["text", "table", "image"],
                default=["text", "table", "image"]
            )
        with col3:
            source_filter = st.selectbox(
                "Source URL Filter",
                ["All"] + st.session_state.ingested_urls,
                index=0
            )
        
        # Multimodal query options
        use_multimodal = st.checkbox("Use Multimodal Query (separate limits per type)", value=False)
        
        if use_multimodal:
            col1, col2, col3 = st.columns(3)
            with col1:
                top_k_text = st.number_input("Top K Text", min_value=1, max_value=20, value=5)
            with col2:
                top_k_table = st.number_input("Top K Tables", min_value=1, max_value=20, value=3)
            with col3:
                top_k_image = st.number_input("Top K Images", min_value=1, max_value=20, value=2)
        
        if st.button("Search", type="primary"):
            if query.strip():
                with st.spinner("Searching..."):
                    try:
                        source_url = None if source_filter == "All" else source_filter
                        
                        if use_multimodal:
                            results = st.session_state.rag_service.query_multimodal(
                                query_text=query,
                                top_k_text=top_k_text,
                                top_k_table=top_k_table,
                                top_k_image=top_k_image,
                                source_url=source_url
                            )
                            
                            # Display multimodal results
                            st.subheader("📝 Text Results")
                            if results['text']:
                                for idx, result in enumerate(results['text']):
                                    with st.expander(f"Text Result {idx + 1} (Score: {result['score']:.4f})"):
                                        st.write(f"**Source:** {result['source_url']}")
                                        st.write(f"**Page:** {result['page']}")
                                        content = result['content']
                                        if isinstance(content, dict):
                                            st.write(content.get('text', ''))
                                        else:
                                            st.write(content)
                                        st.json(result['metadata'])
                            
                            st.subheader("📊 Table Results")
                            if results['table']:
                                for idx, result in enumerate(results['table']):
                                    with st.expander(f"Table Result {idx + 1} (Score: {result['score']:.4f})"):
                                        st.write(f"**Source:** {result['source_url']}")
                                        st.write(f"**Page:** {result['page']}")
                                        content = result['content']
                                        display_table_content(content)
                                        st.json(result['metadata'])
                            
                            st.subheader("🖼️ Image Results")
                            if results['image']:
                                for idx, result in enumerate(results['image']):
                                    with st.expander(f"Image Result {idx + 1} (Score: {result['score']:.4f})"):
                                        st.write(f"**Source:** {result['source_url']}")
                                        st.write(f"**Page:** {result['page']}")
                                        content = result['content']
                                        if isinstance(content, dict):
                                            img_base64 = content.get('image_base64', '')
                                            if img_base64:
                                                display_image_from_base64(
                                                    img_base64,
                                                    f"Image from page {result['page']}"
                                                )
                                        st.json(result['metadata'])
                        else:
                            results = st.session_state.rag_service.query(
                                query_text=query,
                                top_k=top_k,
                                content_types=content_type_filter if content_type_filter else None,
                                source_url=source_url
                            )
                            
                            # Display results
                            st.subheader(f"📋 Search Results ({len(results)} found)")
                            
                            for idx, result in enumerate(results):
                                content_type = result['content_type']
                                
                                if content_type == 'text':
                                    with st.expander(f"📝 Text Result {idx + 1} (Score: {result['score']:.4f})"):
                                        st.write(f"**Source:** {result['source_url']}")
                                        st.write(f"**Page:** {result['page']}")
                                        content = result['content']
                                        if isinstance(content, dict):
                                            st.write(content.get('text', ''))
                                        else:
                                            st.write(content)
                                        st.json(result['metadata'])
                                
                                elif content_type == 'table':
                                    with st.expander(f"📊 Table Result {idx + 1} (Score: {result['score']:.4f})"):
                                        st.write(f"**Source:** {result['source_url']}")
                                        st.write(f"**Page:** {result['page']}")
                                        display_table_content(result['content'])
                                        st.json(result['metadata'])
                                
                                elif content_type == 'image':
                                    with st.expander(f"🖼️ Image Result {idx + 1} (Score: {result['score']:.4f})"):
                                        st.write(f"**Source:** {result['source_url']}")
                                        st.write(f"**Page:** {result['page']}")
                                        content = result['content']
                                        if isinstance(content, dict):
                                            img_base64 = content.get('image_base64', '')
                                            if img_base64:
                                                display_image_from_base64(
                                                    img_base64,
                                                    f"Image from page {result['page']}"
                                                )
                                        st.json(result['metadata'])
                            
                            if not results:
                                st.info("No results found. Try adjusting your query or filters.")
                    except Exception as e:
                        st.error(f"Error during search: {str(e)}")
            else:
                st.warning("Please enter a query")
    
    elif page == "System Stats":
        st.header("📊 System Statistics")
        
        if st.button("Refresh Stats"):
            try:
                stats = st.session_state.rag_service.get_stats()
                
                if stats:
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Collection Name", stats.get('collection_name', 'N/A'))
                    with col2:
                        st.metric("Total Vectors", stats.get('num_entities', 0))
                    with col3:
                        st.metric("Embedding Dimension", stats.get('embedding_dim', 'N/A'))
                    
                    st.json(stats)
                else:
                    st.info("No statistics available")
            except Exception as e:
                st.error(f"Error getting stats: {str(e)}")


if __name__ == "__main__":
    main()

