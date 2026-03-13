"""
Local Embedding Search for Thesaurus
Simple script to search the thesaurus using a local embedding model
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Configuration
CSV_FILE = 'EFT_wordembeddings_preflabel_en.csv'
MODEL_NAME = 'all-MiniLM-L6-v2'  # Fast and efficient local model

def load_model():
    """Load the sentence transformer model"""
    print(f"Loading model: {MODEL_NAME}")
    print("(First run will download ~80MB)")
    model = SentenceTransformer(MODEL_NAME)
    print(f"✓ Model loaded! Embedding dimension: {model.get_sentence_embedding_dimension()}")
    return model

def load_data():
    """Load the CSV with embeddings"""
    print(f"\nLoading data from: {CSV_FILE}")
    df = pd.read_csv(CSV_FILE)
    df['embedding'] = df['embedding'].apply(eval).apply(np.array)
    print(f"✓ Loaded {len(df)} entries")
    return df

def regenerate_embeddings(model, df):
    """Regenerate embeddings using the local model"""
    print("\nRegenerating embeddings with local model...")
    print(f"Processing {len(df)} entries...")
    
    # Generate new embeddings
    df['embedding'] = df['prefLabel_en'].apply(lambda x: model.encode(str(x)))
    
    # Save to new file
    output_file = 'EFT_local_embeddings_preflabel_en.csv'
    df_to_save = df.copy()
    df_to_save['embedding'] = df_to_save['embedding'].apply(lambda x: x.tolist())
    df_to_save.to_csv(output_file, index=False)
    
    print(f"✓ Saved new embeddings to: {output_file}")
    return df

def search(model, df, query, top_n=10):
    """Search for similar terms"""
    # Generate embedding for query
    query_vector = model.encode(query)
    
    # Calculate similarities
    def calc_similarity(emb):
        emb1 = np.array(emb).reshape(1, -1)
        emb2 = query_vector.reshape(1, -1)
        return cosine_similarity(emb1, emb2)[0][0]
    
    df["similarities"] = df['embedding'].apply(calc_similarity)
    
    # Return top results
    results = df.sort_values("similarities", ascending=False).head(top_n)
    return results[['prefLabel_en', 'similarities']]

def main():
    """Main function"""
    print("=" * 60)
    print("Thesaurus Semantic Search - Local Model")
    print("=" * 60)
    
    # Load model and data
    model = load_model()
    df = load_data()
    
    # Check if embeddings are compatible
    first_embedding = df['embedding'].iloc[0]
    model_dim = model.get_sentence_embedding_dimension()
    csv_dim = len(first_embedding)
    
    if csv_dim != model_dim:
        print(f"\n⚠ WARNING: Dimension mismatch!")
        print(f"   CSV embeddings: {csv_dim} dimensions (OpenAI model)")
        print(f"   Local model: {model_dim} dimensions")
        print(f"\n   Embeddings need to be regenerated with the local model.")
        response = input("\n   Regenerate now? (y/n): ").strip().lower()
        
        if response == 'y':
            df = regenerate_embeddings(model, df)
        else:
            print("\nCannot search with incompatible embeddings. Exiting.")
            return
    
    # Interactive search loop
    print("\n" + "=" * 60)
    print("Ready to search! (Type 'quit' to exit)")
    print("=" * 60)
    
    while True:
        query = input("\nEnter search term: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
            
        if not query:
            continue
        
        print(f"\nSearching for: '{query}'")
        results = search(model, df, query, top_n=10)
        
        print("\nTop 10 matches:")
        print("-" * 60)
        for idx, (_, row) in enumerate(results.iterrows(), 1):
            print(f"{idx:2d}. {row['prefLabel_en']:40s} ({row['similarities']:.4f})")

if __name__ == "__main__":
    main()
