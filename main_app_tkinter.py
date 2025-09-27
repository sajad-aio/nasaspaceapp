DEFAULT_EMBEDDER = 'all-MiniLM-L6-v2'


import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, font

# --- additions for optimized search & visualization ---
from wordcloud import WordCloud
from PIL import Image, ImageTk
import io as _io
try:
    import faiss
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False
try:
    from annoy import AnnoyIndex
    HAS_ANNOY = True
except Exception:
    HAS_ANNOY = False
from sklearn.neighbors import NearestNeighbors
# --- end additions ---
import pandas as pd
import numpy as np
import json
import re
from datetime import datetime
import threading
import warnings
warnings.filterwarnings('ignore')

# AI Libraries
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from keybert import KeyBERT
import yake
import os
class SpaceBiologyGUI:
    def __init__(self):
        """Initialize the beautiful GUI application"""
        self.root = tk.Tk()
        self.setup_window()
        self.setup_styles()
        
        # AI Engine variables
        self.articles_df = None
        self.ai_models = {}
        self.search_index = {}
        self.current_article = None
        
        # Create UI
        self.create_main_interface()
        
        # Load AI models in background
        self.show_loading_screen()
        threading.Thread(target=self.initialize_ai_engine, daemon=True).start()
    
    def setup_window(self):
        """Setup main window properties"""
        self.root.title("🚀 Space Biology Knowledge Engine - NASA Challenge")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 800)
        
        # Colors - Blue, White, Accent theme
        self.colors = {
            'primary_blue': '#1e3a8a',      # Deep blue
            'secondary_blue': '#3b82f6',    # Medium blue
            'light_blue': '#dbeafe',        # Light blue
            'accent_orange': '#f59e0b',     # Orange accent
            'white': '#ffffff',
            'light_gray': '#f8fafc',
            'dark_gray': '#64748b',
            'success_green': '#10b981',
            'text_dark': '#1f2937'
        }
        
        self.root.configure(bg=self.colors['light_gray'])
    
    def setup_styles(self):
        """Setup ttk styles for beautiful interface"""
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Configure styles
        self.style.configure('Title.TLabel', 
                           font=('Segoe UI', 24, 'bold'),
                           foreground=self.colors['primary_blue'],
                           background=self.colors['light_gray'])
        
        self.style.configure('Heading.TLabel',
                           font=('Segoe UI', 14, 'bold'),
                           foreground=self.colors['primary_blue'],
                           background=self.colors['white'])
        
        self.style.configure('Info.TLabel',
                           font=('Segoe UI', 10),
                           foreground=self.colors['dark_gray'],
                           background=self.colors['white'])
        
        self.style.configure('Search.TButton',
                           font=('Segoe UI', 12, 'bold'),
                           foreground=self.colors['white'])
        
        self.style.map('Search.TButton',
                      background=[('active', self.colors['secondary_blue']),
                                ('!active', self.colors['primary_blue'])])
    
    def create_main_interface(self):
        """Create the main interface"""
        # Main container
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Create different screens
        self.create_home_screen()
        self.create_article_screen()
        self.create_loading_screen()
        
        # Show home screen initially
        self.show_home_screen()
    
    def create_home_screen(self):
        """Create beautiful home/search screen"""
        self.home_frame = ttk.Frame(self.main_frame)
        
        # Header
        header_frame = ttk.Frame(self.home_frame)
        header_frame.pack(fill=tk.X, pady=(0, 30))
        
        title_label = ttk.Label(header_frame, 
                              text="🚀 Space Biology Knowledge Engine",
                              style='Title.TLabel')
        title_label.pack()
        
        subtitle_label = ttk.Label(header_frame,
                                 text="AI-Powered Analysis of 608 NASA Space Biology Publications",
                                 font=('Segoe UI', 12),
                                 foreground=self.colors['dark_gray'],
                                 background=self.colors['light_gray'])
        subtitle_label.pack(pady=(5, 0))
        
        # Search section
        search_frame = tk.Frame(self.home_frame, bg=self.colors['white'], relief=tk.RAISED, bd=2)
        search_frame.pack(fill=tk.X, pady=(0, 20), padx=20, ipady=20)
        
        search_title = ttk.Label(search_frame,
                               text="🔍 Search Space Biology Research",
                               font=('Segoe UI', 16, 'bold'),
                               foreground=self.colors['primary_blue'],
                               background=self.colors['white'])
        search_title.pack(pady=(10, 15))
        
        # Search input
        search_input_frame = ttk.Frame(search_frame)
        search_input_frame.pack(pady=(0, 15))
        
        self.search_var = tk.StringVar()
        self.search_entry = tk.Entry(search_input_frame,
                                   textvariable=self.search_var,
                                   font=('Segoe UI', 14),
                                   width=50,
                                   relief=tk.FLAT,
                                   bd=5)
        self.search_entry.pack(side=tk.LEFT, padx=(0, 10))
        self.search_entry.bind('<Return>', self.perform_search)
        
        self.search_button = tk.Button(search_input_frame,
                                     text="🚀 Search",
                                     font=('Segoe UI', 12, 'bold'),
                                     bg=self.colors['primary_blue'],
                                     fg=self.colors['white'],
                                     relief=tk.FLAT,
                                     padx=20,
                                     pady=8,
                                     command=self.perform_search,
                                     cursor='hand2')
        self.search_button.pack(side=tk.LEFT)
        
        # Search examples
        examples_label = ttk.Label(search_frame,
                                 text="Examples: 'bone loss microgravity', 'cardiovascular effects', 'immune system space'",
                                 font=('Segoe UI', 10, 'italic'),
                                 foreground=self.colors['dark_gray'],
                                 background=self.colors['white'])
        examples_label.pack()
        
        # Status section
        self.status_frame = tk.Frame(self.home_frame, bg=self.colors['light_blue'], relief=tk.RAISED, bd=1)
        self.status_frame.pack(fill=tk.X, pady=(0, 10), padx=20, ipady=15)
        
        self.status_label = ttk.Label(self.status_frame,
                                    text="🔄 Loading AI models...",
                                    font=('Segoe UI', 12),
                                    foreground=self.colors['primary_blue'],
                                    background=self.colors['light_blue'])
        self.status_label.pack()
        
        # Quick stats (will be populated after loading)
        self.stats_frame = tk.Frame(self.home_frame, bg=self.colors['white'], relief=tk.RAISED, bd=1)
        self.stats_frame.pack(fill=tk.X, padx=20, ipady=20)
        
        stats_title = ttk.Label(self.stats_frame,
                              text="📊 Database Statistics",
                              font=('Segoe UI', 14, 'bold'),
                              foreground=self.colors['primary_blue'],
                              background=self.colors['white'])
        stats_title.pack(pady=(10, 15))
        
        self.stats_content = ttk.Label(self.stats_frame,
                                     text="Loading...",
                                     font=('Segoe UI', 11),
                                     foreground=self.colors['dark_gray'],
                                     background=self.colors['white'])
        self.stats_content.pack()
    
    def create_article_screen(self):
        """Create article display screen"""
        self.article_frame = ttk.Frame(self.main_frame)
        
        # Header with back button
        header_frame = ttk.Frame(self.article_frame)
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        back_button = tk.Button(header_frame,
                              text="← Back to Search",
                              font=('Segoe UI', 11),
                              bg=self.colors['secondary_blue'],
                              fg=self.colors['white'],
                              relief=tk.FLAT,
                              padx=15,
                              pady=5,
                              command=self.show_home_screen,
                              cursor='hand2')
        back_button.pack(side=tk.LEFT)
        
        # Create scrollable content
        canvas = tk.Canvas(self.article_frame, bg=self.colors['light_gray'])
        scrollbar = ttk.Scrollbar(self.article_frame, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Bind mouse wheel
        self.root.bind_all("<MouseWheel>", self._on_mousewheel)
        self.canvas = canvas
    
    def create_loading_screen(self):
        """Create loading screen"""
        self.loading_frame = ttk.Frame(self.main_frame)
        
        # Center content
        center_frame = ttk.Frame(self.loading_frame)
        center_frame.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        
        # Loading animation (text-based)
        self.loading_label = ttk.Label(center_frame,
                                     text="🚀 Initializing AI Models...",
                                     font=('Segoe UI', 18, 'bold'),
                                     foreground=self.colors['primary_blue'])
        self.loading_label.pack(pady=20)
        
        self.loading_detail = ttk.Label(center_frame,
                                      text="Loading advanced AI models for space biology analysis",
                                      font=('Segoe UI', 12),
                                      foreground=self.colors['dark_gray'])
        self.loading_detail.pack()
        
        # Progress indicator
        self.progress = ttk.Progressbar(center_frame, mode='indeterminate', length=300)
        self.progress.pack(pady=30)
        self.progress.start()
    
    def show_loading_screen(self):
        """Show loading screen"""
        self.hide_all_frames()
        self.loading_frame.pack(fill=tk.BOTH, expand=True)
    
    def show_home_screen(self):
        """Show home screen"""
        self.hide_all_frames()
        self.home_frame.pack(fill=tk.BOTH, expand=True)
    
    def show_article_screen(self):
        """Show article screen"""
        self.hide_all_frames()
        self.article_frame.pack(fill=tk.BOTH, expand=True)
    
    def hide_all_frames(self):
        """Hide all screens"""
        for frame in [self.home_frame, self.article_frame, self.loading_frame]:
            frame.pack_forget()
    
    def initialize_ai_engine(self):
        """Initialize AI engine in background thread with detailed progress"""
        try:
            # Step 1: Load lightweight models first
            self.root.after(0, lambda: self.update_loading_status("Step 1/4: Loading basic models...", 10))
            
            # YAKE (lightweight)
            self.ai_models['keyword_extractor'] = yake.KeywordExtractor(
                lan="en", n=3, dedupLim=0.9, top=20
            )
            
            # TF-IDF (lightweight)
            self.ai_models['tfidf'] = TfidfVectorizer(
                max_features=2000, stop_words='english',
                ngram_range=(1, 3), min_df=2, max_df=0.8
            )
            
            # Step 2: Load embedding model
            self.root.after(0, lambda: self.update_loading_status("Step 2/4: Loading sentence transformer...", 30))
            
            try:
                self.ai_models['embedder'] = SentenceTransformer('all-MiniLM-L6-v2')
                print("  ✅ SentenceTransformer (all-MiniLM-L6-v2)")
            except:
                print("  ⚠️ Using MiniLM fallback...")
                self.ai_models['embedder'] = SentenceTransformer('all-MiniLM-L6-v2')
                print("  ✅ SentenceTransformer (MiniLM)")
            
            # Step 3: Load summarization models
            self.root.after(0, lambda: self.update_loading_status("Step 3/4: Loading AI summarization models...", 60))
            
            # BART (required)
            self.ai_models['summarizer'] = pipeline(
                "summarization", 
                model="facebook/bart-large-cnn",
                device=-1
            )
            print("  ✅ BART Summarization Model")
            
            # T5 (optional - better quality)
            try:
                print("  🔄 Loading T5-base (this may take a moment)...")
                self.ai_models['t5_model'] = AutoModelForSeq2SeqLM.from_pretrained("t5-base")
                self.ai_models['t5_tokenizer'] = AutoTokenizer.from_pretrained("t5-base")
                print("  ✅ T5-base Model")
            except:
                print("  ⚠️ T5 not available, using BART only")
                self.ai_models['t5_model'] = None
                self.ai_models['t5_tokenizer'] = None
            
            # KeyBERT (optional - better keywords)
            try:
                self.root.after(0, lambda: self.update_loading_status("Loading KeyBERT for better keywords...", 75))
                self.ai_models['keybert'] = KeyBERT('all-MiniLM-L6-v2')
                print("  ✅ KeyBERT Model")
            except:
                print("  ⚠️ KeyBERT not available, using YAKE only")
                self.ai_models['keybert'] = None
            
            # Step 4: Load database
            self.root.after(0, lambda: self.update_loading_status("Step 4/4: Loading article database...", 90))
            
            success = self.load_articles_database()
            
            if success:
                self.root.after(0, lambda: self.update_loading_status("✅ All systems ready!", 100))
                self.root.after(1000, self.on_initialization_complete)  # Small delay to show completion
            else:
                self.root.after(0, lambda: self.show_error("Failed to load articles database"))
                
        except Exception as e:
            self.root.after(0, lambda: self.show_error(f"Initialization failed: {str(e)}"))
    
    def update_loading_status(self, message, percent=None):
        """Update the loading label and optionally the progress bar"""
        try:
            if hasattr(self, 'loading_label'):
                try:
                    self.loading_label.config(text=message)
                except Exception:
                    pass
            if percent is not None:
                try:
                    if hasattr(self, 'progress_var'):
                        self.progress_var.set(percent)
                    if hasattr(self, 'progress_bar'):
                        self.progress_bar.update_idletasks()
                except Exception:
                    pass
        except Exception as e:
            print(f'update_loading_status error: {e}')

    
    def create_loading_screen(self):
        """Create enhanced loading screen with progress"""
        self.loading_frame = ttk.Frame(self.main_frame)
        
        # Center content
        center_frame = ttk.Frame(self.loading_frame)
        center_frame.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        
        # Loading animation
        self.loading_label = ttk.Label(center_frame,
                                     text="🚀 Space Biology AI Engine",
                                     font=('Segoe UI', 18, 'bold'),
                                     foreground=self.colors['primary_blue'])
        self.loading_label.pack(pady=20)
        
        self.loading_detail = ttk.Label(center_frame,
                                      text="Initializing advanced AI models...",
                                      font=('Segoe UI', 12),
                                      foreground=self.colors['dark_gray'])
        self.loading_detail.pack()
        
        # Progress indicator
        self.progress = ttk.Progressbar(center_frame, mode='indeterminate', length=400)
        self.progress.pack(pady=20)
        self.progress.start()
        
        # Progress label
        self.loading_progress_label = ttk.Label(center_frame,
                                              text="Starting...",
                                              font=('Segoe UI', 10),
                                              foreground=self.colors['dark_gray'])
        self.loading_progress_label.pack(pady=5)
        
        # Tips
        tips_label = ttk.Label(center_frame,
                             text="💡 Tip: First startup takes longer due to AI model downloads",
                             font=('Segoe UI', 9),
                             foreground=self.colors['accent_orange'])
        tips_label.pack(pady=10)
    
    def update_loading_status(self, message, percent=None):
        """Update the loading label and optionally the progress bar"""
        try:
            if hasattr(self, 'loading_label'):
                try:
                    self.loading_label.config(text=message)
                except Exception:
                    pass
            if percent is not None:
                try:
                    if hasattr(self, 'progress_var'):
                        self.progress_var.set(percent)
                    if hasattr(self, 'progress_bar'):
                        self.progress_bar.update_idletasks()
                except Exception:
                    pass
        except Exception as e:
            print(f'update_loading_status error: {e}')

    
    def load_articles_database(self):
        """Load articles from CSV"""
        try:
            self.articles_df = pd.read_csv('space_biology_articles_20250920_102813.csv')
            print("✅ Dataset loaded successfully")
            
            # این خط رو اضافه کن:
            self.prepare_search_index()
            
            return True
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            return False
    
    def prepare_search_index(self):
        """Prepare search index for fast searching (uses existing memmap if present)."""
        try:
            memmap_path = 'embeddings.memmap'
            shape_path = memmap_path + '.shape.json'
            # try to load existing memmap + shape
            if os.path.exists(memmap_path) and os.path.exists(shape_path):
                try:
                    import json as _json
                    s = _json.load(open(shape_path, 'r'))
                    n, dim = s.get('n'), s.get('dim')
                    if n and dim:
                        emb = np.memmap(memmap_path, dtype='float32', mode='r', shape=(n, dim))
                        valid_articles = self.articles_df[
                            (self.articles_df['status'] == 'success') &
                            (self.articles_df['full_text'].notna()) &
                            (self.articles_df['full_text'].str.len() > 100)
                        ].copy().reset_index(drop=True)
                        if len(valid_articles) == 0:
                            self.search_index = {}
                            return
                        self.search_index = {
                            'articles': valid_articles,
                            'texts': None,
                            'embeddings_path': memmap_path,
                            'embeddings_shape': (n, dim)
                        }
                        try:
                            self.build_vector_index()
                        except Exception as e:
                            print('Index build failed from memmap:', e)
                        return
                except Exception as e:
                    print('Failed to load existing memmap:', e)

            # else compute embeddings and save memmap
            valid_articles = self.articles_df[
                (self.articles_df['status'] == 'success') &
                (self.articles_df['full_text'].notna()) &
                (self.articles_df['full_text'].str.len() > 100)
            ].copy().reset_index(drop=True)
            if len(valid_articles) == 0:
                self.search_index = {}
                return

            search_texts = []
            for _, article in valid_articles.iterrows():
                parts = []
                if pd.notna(article.get('extracted_title')):
                    parts.append(str(article['extracted_title']))
                if pd.notna(article.get('abstract')):
                    parts.append(str(article['abstract']))
                if pd.notna(article.get('full_text')):
                    parts.append(str(article['full_text'])[:1000])
                search_texts.append('. '.join(parts))

            batch_size = 64
            all_embeddings = []
            embedder = self.ai_models.get('embedder')
            if embedder is None:
                try:
                    from sentence_transformers import SentenceTransformer
                    print('Lazy-loading embedder all-MiniLM-L6-v2 (lightweight).')
                    self.ai_models['embedder'] = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
                    embedder = self.ai_models['embedder']
                except Exception as e:
                    print('Failed to lazy-load embedder:', e)
                    raise RuntimeError('Embedder not available')

            for i in range(0, len(search_texts), batch_size):
                batch = search_texts[i:i+batch_size]
                embs = embedder.encode(batch, convert_to_tensor=False, show_progress_bar=False)
                embs = np.asarray(embs, dtype=np.float32)
                all_embeddings.append(embs)

            embeddings = np.vstack(all_embeddings).astype(np.float32)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            embeddings = embeddings / norms

            # write memmap and shape
            try:
                n, dim = embeddings.shape
                fp = np.memmap('embeddings.memmap', dtype='float32', mode='w+', shape=(n, dim))
                fp[:] = embeddings[:]
                fp.flush()
                try:
                    import json as _json
                    _json.dump({'n': n, 'dim': dim}, open('embeddings.memmap.shape.json', 'w'))
                except Exception:
                    pass
                self.search_index = {
                    'articles': valid_articles,
                    'texts': search_texts,
                    'embeddings_path': '/mnt/data/embeddings.memmap',
                    'embeddings_shape': (n, dim)
                }
            except Exception as e:
                print('Memmap save failed:', e)
                self.search_index = {
                    'articles': valid_articles,
                    'texts': search_texts,
                    'embeddings': embeddings
                }

            try:
                self.build_vector_index()
            except Exception as e:
                print('Index build failed after computing embeddings:', e)
        except Exception as e:
            print('prepare_search_index error:', e)

    
    def get_embeddings_matrix(self):
        """Return embeddings matrix as numpy array or memmap"""
        try:
            idx = self.search_index or {}
            if 'embeddings' in idx and idx['embeddings'] is not None:
                return idx['embeddings']
            if 'embeddings_path' in idx and 'embeddings_shape' in idx:
                return np.memmap(idx['embeddings_path'], dtype='float32', mode='r', shape=tuple(idx['embeddings_shape']))
        except Exception as e:
            print(f'get_embeddings_matrix error: {e}')
        return None

    def build_vector_index(self):
        """Build a fast vector index (FAISS/Annoy/Sklearn) over embeddings."""
        embs = self.get_embeddings_matrix()
        if embs is None:
            raise AttributeError('No embeddings available for index')
        n, dim = embs.shape
        self.search_index['vector_index'] = {'type': None, 'index': None}
        # Prefer FAISS (exact, fast)
        if HAS_FAISS:
            try:
                index = faiss.IndexFlatIP(dim)
                index.add(embs)
                self.search_index['vector_index'] = {'type': 'faiss', 'index': index}
                print(f'FAISS index built with {n} vectors, dim={dim}')
                return
            except Exception as e:
                print('FAISS index build failed:', e)
        # Fallback to Annoy (approximate)
        if HAS_ANNOY:
            try:
                annoy_index = AnnoyIndex(dim, 'angular')
                for i in range(n):
                    annoy_index.add_item(i, embs[i].tolist())
                annoy_index.build(20)
                self.search_index['vector_index'] = {'type': 'annoy', 'index': annoy_index, 'dim': dim}
                print(f'Annoy index built with {n} vectors, dim={dim}')
                return
            except Exception as e:
                print('Annoy index build failed:', e)
        # Fallback to Sklearn
        try:
            nbrs = NearestNeighbors(metric='cosine', n_neighbors=min(50, n))
            nbrs.fit(embs)
            self.search_index['vector_index'] = {'type': 'sklearn', 'index': nbrs}
            print(f'NearestNeighbors index built with {n} vectors, dim={dim}')
        except Exception as e:
            print('Sklearn NearestNeighbors build failed:', e)

    def _vector_search(self, query_vec, top_k=10):
        """Search nearest neighbors and return (indices, similarities)."""
        # Ensure np array shape (1, d) and normalized
        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        q = q / norm

        idx_meta = (self.search_index or {}).get('vector_index')
        embs = self.get_embeddings_matrix()

        if idx_meta and idx_meta.get('index') is not None:
            t = idx_meta.get('type')
            if t == 'faiss':
                D, I = idx_meta['index'].search(q, top_k)
                return I[0].tolist(), D[0].tolist()
            elif t == 'annoy':
                ids, dists = idx_meta['index'].get_nns_by_vector(q[0].tolist(), top_k, include_distances=True)
                # refine similarities exactly if embeddings available
                if embs is not None and len(ids) > 0:
                    sims = (embs[ids] @ q[0])
                    return ids, sims.tolist()
                # rough conversion
                sims = [1.0 - d for d in dists]
                return ids, sims
            elif t == 'sklearn':
                dists, inds = idx_meta['index'].kneighbors(q, n_neighbors=top_k)
                sims = (1.0 - dists[0])
                return inds[0].tolist(), sims.tolist()

        # Brute-force fallback
        if embs is None:
            return [], []
        sims = embs @ q[0]
        top_idx = np.argsort(-sims)[:top_k]
        return top_idx.tolist(), sims[top_idx].tolist()

    def on_initialization_complete(self):
        """Called when AI engine is ready"""
        self.progress.stop()
        
        # Update status
        self.status_label.config(text="✅ AI Engine Ready - Search enabled!")
        
        # Update stats
        total_articles = len(self.articles_df) if self.articles_df is not None else 0
        valid_articles = len(self.search_index.get('articles', []))
        
        stats_text = f"Total Articles: {total_articles} | Searchable: {valid_articles} | AI Models: Ready"
        self.stats_content.config(text=stats_text)
        
        # Show home screen
        self.show_home_screen()
        
        # Enable search
        self.search_button.config(state='normal')
        self.search_entry.config(state='normal')
    
    def show_error(self, message):
        """Show error message"""
        self.show_home_screen()
        self.status_label.config(text=f"❌ Error: {message}")
        messagebox.showerror("Error", message)
    
    def perform_search(self, event=None):
        """Perform search when button clicked or Enter pressed"""
        query = self.search_var.get().strip()
        if not query:
            messagebox.showwarning("Warning", "Please enter a search term")
            return
        
        if not self.search_index:
            messagebox.showerror("Error", "Search index not ready")
            return
        
        # Show searching status
        self.search_button.config(text="Searching...", state='disabled')
        self.status_label.config(text="🔍 Searching and analyzing...")
        
        # Perform search in thread to avoid blocking UI
        threading.Thread(target=self._perform_search_thread, args=(query,), daemon=True).start()
    
    def _perform_search_thread(self, query):
        """Perform search in background thread"""
        try:
            # Semantic search
            search_results = self.semantic_search(query)
            
            if not search_results:
                self.root.after(0, lambda: self.show_no_results(query))
                return
            
            # Process best match with AI
            best_match = search_results[0]
            ai_result = self.process_article_with_ai(best_match['article_data'])
            
            # Show results on main thread
            self.root.after(0, lambda: self.display_article(ai_result, query))
            
        except Exception as e:
            self.root.after(0, lambda: self.show_error(f"Search failed: {str(e)}"))
        finally:
            self.root.after(0, self.reset_search_button)
    
    def semantic_search(self, query, top_k=10):
        """Perform semantic search"""
        try:
            embedder = self.ai_models.get('embedder')
            if embedder is None:
                return []
            q_emb = embedder.encode([query], convert_to_tensor=False, show_progress_bar=False)[0]
            inds, sims = self._vector_search(q_emb, top_k=top_k)

            results = []
            articles_df = self.search_index.get('articles')
            if articles_df is None or len(inds) == 0:
                return results

            for i, idx in enumerate(inds):
                article = articles_df.iloc[int(idx)]
                results.append({
                    'article_id': int(article['article_id']),
                    'title': article.get('extracted_title'),
                    'similarity_score': float(sims[i]) if i < len(sims) else 0.0,
                    'article_data': article.to_dict()
                })
            return results
        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    def process_article_with_ai(self, article_data):
        """Process article with complete AI analysis"""
        try:
            full_text = str(article_data.get('full_text', ''))
            abstract = str(article_data.get('abstract', ''))
            
            if len(full_text) < 50:
                return {'status': 'error', 'error': 'Insufficient text'}
            
            # AI processing
            sections = self.detect_article_sections(full_text)
            summaries = self.create_enhanced_summaries(full_text, abstract)
            keywords = self.extract_hybrid_keywords(full_text)
            topic = self.classify_research_topic(full_text, abstract)
            similar_articles = self.find_similar_articles(article_data.get('article_id'), full_text, keywords, topic)
            content_analysis = self.analyze_content(full_text, sections)
            
            return {
                'status': 'success',
                'article_id': article_data.get('article_id'),
                'title': article_data.get('extracted_title'),
                'url': article_data.get('url'),
                'authors': article_data.get('authors'),
                'sections': sections,
                'summaries': summaries,
                'keywords': keywords,
                'topic': topic,
                'similar_articles': similar_articles,
                'content_analysis': content_analysis,
                'full_text': full_text,
                'abstract': abstract
            }
            
        except Exception as e:
            return {'status': 'error', 'error': str(e)}
    
    def detect_article_sections(self, text):
        """Detect article sections"""
        sections = {
            'introduction': '', 'methods': '', 'results': '',
            'discussion': '', 'conclusion': '', 'references': ''
        }
        
        patterns = {
            "introduction": r'^\s*(introduction|background|overview)\s*:?\s*$',
            "methods": r'^\s*(methods?|methodology|experimental|materials?)\s*:?\s*$',
            "results": r'^\s*(results?|findings|outcomes?)\s*:?\s*$',
            "discussion": r'^\s*(discussion|analysis)\s*:?\s*$',
            "conclusion": r'^\s*(conclusion|summary|conclusions?)\s*:?\s*$',
            "references": r'^\s*(references?|bibliography|citations?)\s*:?\s*$'
        }
        
        paragraphs = re.split(r'\n\s*\n', text)
        current_section = "unknown"
        
        for p in paragraphs:
            p = p.strip()
            if not p:
                continue
            
            first_line = p.split('\n')[0].strip().lower()
            
            for section_name, pattern in patterns.items():
                if re.match(pattern, first_line, re.IGNORECASE):
                    current_section = section_name
                    break
            
            if current_section in sections:
                sections[current_section] += p + "\n\n"
        
        return sections
    
    def create_enhanced_summaries(self, full_text, abstract):
        """Create multi-level summaries - Fixed version"""
        summaries = {'tldr': '', 'medium': '', 'detailed': ''}
        
        try:
            # Ensure we have valid text
            if not isinstance(full_text, str):
                full_text = str(full_text)
            if not isinstance(abstract, str):
                abstract = str(abstract)
                
            # Clean and prepare text
            clean_text = ' '.join(full_text.split())
            clean_abstract = ' '.join(abstract.split())
            
            # Use abstract if meaningful, otherwise use beginning of text
            if len(clean_abstract) > 100 and clean_abstract.lower() != 'nan':
                summary_base = clean_abstract[:1500]
            else:
                summary_base = clean_text[:1500]
            
            # Skip empty or very short text
            if len(summary_base) < 100:
                summaries['tldr'] = "Text too short for meaningful summarization"
                summaries['medium'] = "Insufficient content available"
                summaries['detailed'] = "Please check the original article for full content"
                return summaries
            
            # TL;DR Summary
            try:
                if self.ai_models.get('t5_model') and self.ai_models.get('t5_tokenizer'):
                    # T5 approach
                    input_text = f"summarize: {summary_base[:400]}"
                    inputs = self.ai_models['t5_tokenizer'](
                        input_text, return_tensors="pt", truncation=True, max_length=512
                    )
                    outputs = self.ai_models['t5_model'].generate(
                        inputs['input_ids'], max_length=80, min_length=20, 
                        do_sample=False, num_beams=4
                    )
                    tldr_text = self.ai_models['t5_tokenizer'].decode(outputs[0], skip_special_tokens=True)
                    summaries['tldr'] = tldr_text if tldr_text else summary_base[:200] + "..."
                else:
                    # BART fallback
                    result = self.ai_models['summarizer'](
                        summary_base[:800], max_length=60, min_length=15, do_sample=False
                    )
                    summaries['tldr'] = result[0]['summary_text']
            except Exception as e:
                print(f"TL;DR summarization error: {e}")
                # Extract first meaningful sentence
                sentences = summary_base.split('.')
                meaningful_sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
                summaries['tldr'] = meaningful_sentences[0][:150] + "..." if meaningful_sentences else summary_base[:150] + "..."
            
            # Medium Summary
            try:
                medium_input = clean_text[:2000]
                result = self.ai_models['summarizer'](
                    medium_input, max_length=180, min_length=80, do_sample=False
                )
                summaries['medium'] = result[0]['summary_text']
            except Exception as e:
                print(f"Medium summarization error: {e}")
                # Extract key sentences
                sentences = clean_text.split('.')
                key_sentences = []
                for sentence in sentences[:10]:
                    if any(word in sentence.lower() for word in ['result', 'found', 'show', 'demonstrate', 'conclude']):
                        key_sentences.append(sentence.strip())
                    if len(' '.join(key_sentences)) > 300:
                        break
                summaries['medium'] = ' '.join(key_sentences) if key_sentences else clean_text[:400] + "..."
            
            # Detailed Summary
            try:
                detailed_input = clean_text[:3500]
                result = self.ai_models['summarizer'](
                    detailed_input, max_length=350, min_length=150, do_sample=False
                )
                summaries['detailed'] = result[0]['summary_text']
            except Exception as e:
                print(f"Detailed summarization error: {e}")
                # Extract abstract + key findings
                if len(clean_abstract) > 50 and clean_abstract.lower() != 'nan':
                    detailed_summary = "Abstract: " + clean_abstract[:300]
                else:
                    detailed_summary = ""
                
                # Add method and results info
                methods_match = re.search(r'(method[s]?.*?results)', clean_text.lower())
                results_match = re.search(r'(results?.*?conclusion)', clean_text.lower())
                
                if methods_match:
                    detailed_summary += "\n\nMethods & Results: " + methods_match.group(1)[:200] + "..."
                elif results_match:
                    detailed_summary += "\n\nResults: " + results_match.group(1)[:200] + "..."
                else:
                    detailed_summary += "\n\nContent: " + clean_text[:500] + "..."
                
                summaries['detailed'] = detailed_summary
                
        except Exception as e:
            print(f"Overall summarization error: {e}")
            # Ultimate fallback
            text_preview = clean_text[:300] if len(clean_text) > 300 else clean_text
            summaries = {
                'tldr': f"Space biology research article. {text_preview[:100]}...",
                'medium': f"This article discusses space biology research. {text_preview[:200]}...",
                'detailed': f"Full content preview: {text_preview}..."
            }
        
        return summaries
    
    def extract_hybrid_keywords(self, text):
        """Extract keywords using hybrid method - Fixed version"""
        try:
            # Ensure text is string
            if not isinstance(text, str):
                text = str(text)
            
            keybert_keywords = []
            if self.ai_models.get('keybert'):
                try:
                    results = self.ai_models['keybert'].extract_keywords(
                        text, keyphrase_ngram_range=(1, 3), stop_words='english',
                        top_n=15, use_mmr=True, diversity=0.5
                    )
                    # Ensure keywords are strings
                    keybert_keywords = [(str(kw), float(score)) for kw, score in results if isinstance(kw, str)]
                except Exception as e:
                    print(f"KeyBERT error: {e}")
            
            yake_keywords = []
            try:
                yake_results = self.ai_models['keyword_extractor'].extract_keywords(text)
                # Ensure keywords are strings  
                yake_keywords = [(float(score), str(keyword)) for score, keyword in yake_results if isinstance(keyword, str)]
            except Exception as e:
                print(f"YAKE error: {e}")
            
            space_terms = [
                'microgravity', 'spaceflight', 'space', 'weightless', 'gravity',
                'bone', 'muscle', 'cardiovascular', 'cell', 'cellular',
                'radiation', 'astronaut', 'mission', 'ISS', 'orbit', 'tissue',
                'protein', 'gene', 'mice', 'mouse', 'experiment'
            ]
            
            combined_keywords = {}
            
            # Add KeyBERT keywords
            for keyword, score in keybert_keywords:
                keyword_str = str(keyword).strip()
                if keyword_str and len(keyword_str) > 1:
                    combined_keywords[keyword_str.lower()] = {
                        'keyword': keyword_str.title(),
                        'keybert_score': float(score),
                        'yake_score': None,
                        'is_space_biology': any(term in keyword_str.lower() for term in space_terms),
                        'source': 'keybert'
                    }
            
            # Add YAKE keywords
            for score, keyword in yake_keywords:
                keyword_str = str(keyword).strip()
                if keyword_str and len(keyword_str) > 1:
                    keyword_lower = keyword_str.lower()
                    if keyword_lower in combined_keywords:
                        combined_keywords[keyword_lower]['yake_score'] = float(score)
                        combined_keywords[keyword_lower]['source'] = 'hybrid'
                    else:
                        combined_keywords[keyword_lower] = {
                            'keyword': keyword_str.title(),
                            'keybert_score': None,
                            'yake_score': float(score),
                            'is_space_biology': any(term in keyword_lower for term in space_terms),
                            'source': 'yake'
                        }
            
            # Calculate final scores
            final_keywords = []
            for keyword_lower, data in combined_keywords.items():
                try:
                    final_score = 0
                    
                    if data['keybert_score'] is not None:
                        final_score += float(data['keybert_score']) * 0.6
                    
                    if data['yake_score'] is not None:
                        final_score += (1 - float(data['yake_score'])) * 0.4
                    
                    if data['is_space_biology']:
                        final_score += 0.3
                    
                    data['final_score'] = round(final_score, 3)
                    
                    # Only add if keyword is meaningful
                    if len(data['keyword']) > 2 and final_score > 0:
                        final_keywords.append(data)
                        
                except Exception as e:
                    print(f"Error processing keyword {keyword_lower}: {e}")
                    continue
            
            # Sort and return top keywords
            final_keywords.sort(key=lambda x: x['final_score'], reverse=True)
            return final_keywords[:15]
            
        except Exception as e:
            print(f"Keyword extraction error: {e}")
            # Simple fallback using text frequency
            return self.simple_keyword_fallback(text)
    
    def simple_keyword_fallback(self, text):
        """Simple keyword extraction fallback"""
        try:
            # Basic word frequency analysis
            words = re.findall(r'\b[a-zA-Z]{4,}\b', str(text).lower())
            space_terms = [
                'microgravity', 'spaceflight', 'space', 'weightless', 'gravity',
                'bone', 'muscle', 'cardiovascular', 'cell', 'cellular',
                'radiation', 'astronaut', 'mission', 'tissue', 'protein'
            ]
            
            word_freq = {}
            for word in words:
                if word not in ['this', 'that', 'with', 'from', 'were', 'been', 'have']:
                    word_freq[word] = word_freq.get(word, 0) + 1
            
            keywords = []
            for word, freq in sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:15]:
                is_space = any(term in word for term in space_terms)
                score = freq * (2 if is_space else 1) / len(words)
                
                keywords.append({
                    'keyword': word.title(),
                    'final_score': round(score, 3),
                    'is_space_biology': is_space,
                    'source': 'frequency'
                })
            
            return keywords[:12]
            
        except:
            return []
    
    def classify_research_topic(self, full_text, abstract):
        """Classify research topic"""
        topics_keywords = {
            'Bone Health & Skeletal System': ['bone', 'skeletal', 'osteo', 'calcium', 'mineral'],
            'Muscle Function & Physiology': ['muscle', 'muscular', 'myosin', 'actin', 'atrophy'],
            'Cardiovascular System': ['cardiovascular', 'heart', 'cardiac', 'blood', 'vascular'],
            'Immune System Response': ['immune', 'immunity', 'antibody', 'lymphocyte', 'infection'],
            'Cellular & Molecular Biology': ['cell', 'cellular', 'molecular', 'protein', 'enzyme'],
            'Genetics & Gene Expression': ['gene', 'genetic', 'DNA', 'RNA', 'expression'],
            'Radiation & Space Environment': ['radiation', 'cosmic', 'radioactive', 'exposure'],
            'Animal Models & Testing': ['mice', 'mouse', 'rat', 'animal', 'model'],
            'Spaceflight & Mission Studies': ['spaceflight', 'space', 'flight', 'mission', 'astronaut'],
            'Microgravity Effects': ['microgravity', 'weightless', 'gravity', 'unloading']
        }
        
        try:
            analysis_text = (abstract + " " + full_text[:1000]).lower()
            
            topic_scores = {}
            for topic_name, keywords in topics_keywords.items():
                score = sum(analysis_text.count(keyword) for keyword in keywords)
                if score > 0:
                    topic_scores[topic_name] = score
            
            if topic_scores:
                best_topic = max(topic_scores, key=topic_scores.get)
                confidence = topic_scores[best_topic] / sum(topic_scores.values())
                return {
                    'name': best_topic,
                    'confidence': round(confidence, 3),
                    'all_scores': topic_scores
                }
            else:
                return {
                    'name': 'General Space Biology',
                    'confidence': 0.5,
                    'all_scores': {}
                }
        except Exception as e:
            return {'name': 'Unknown', 'confidence': 0.0}
    
    def find_similar_articles(self, current_article_id, text, keywords, topic, top_k=5):
        """Find similar articles using advanced recommendation system"""
        if not self.search_index:
            return []
        try:
            embedder = self.ai_models.get('embedder')
            if embedder is None:
                return []
            q_emb = embedder.encode([text[:1500]], convert_to_tensor=False, show_progress_bar=False)[0]
            articles_df = self.search_index.get('articles')
            if articles_df is None or len(articles_df) == 0:
                return []

            neighbor_k = min(max(top_k * 10, top_k), len(articles_df))
            inds, sims = self._vector_search(q_emb, top_k=neighbor_k)

            current_keywords = [kw['keyword'].lower() for kw in keywords[:8]] if keywords else []
            current_topic = topic.get('name', '').lower()

            candidate_articles = []
            for i, idx in enumerate(inds):
                article = articles_df.iloc[int(idx)]
                text_sim = float(sims[i]) if i < len(sims) else 0.0

                if int(article['article_id']) == int(current_article_id):
                    continue

                scores = self.calculate_recommendation_scores(article, current_keywords, current_topic, text_sim)
                final_score = (
                    scores['text_similarity'] * 0.4 +
                    scores['keyword_similarity'] * 0.3 +
                    scores['topic_similarity'] * 0.2 +
                    scores['diversity_bonus'] * 0.1
                )
                candidate_articles.append({
                    'article': article,
                    'scores': scores,
                    'final_score': final_score,
                    'recommendation_reason': self.generate_recommendation_reason(scores)
                })

            candidate_articles.sort(key=lambda x: x['final_score'], reverse=True)

            recommendations = []
            for candidate in candidate_articles[:top_k]:
                article = candidate['article']
                scores = candidate['scores']
                recommendations.append({
                    'article_id': int(article['article_id']),
                    'title': article.get('extracted_title'),
                    'similarity_score': round(scores['text_similarity'], 3),
                    'recommendation_reason': candidate['recommendation_reason'],
                    'abstract': str(article.get('abstract', ''))[:150] + '...',
                    'clickable': True
                })
            return recommendations
        except Exception as e:
            print(f"Recommendation error: {e}")
            return []
    
    def calculate_recommendation_scores(self, article, current_keywords, current_topic, text_similarity):
        """Calculate recommendation scores"""
        scores = {
            'text_similarity': float(text_similarity),
            'keyword_similarity': 0.0,
            'topic_similarity': 0.0,
            'diversity_bonus': 0.0
        }
        
        try:
            article_text = str(article.get('full_text', ''))[:1000].lower()
            
            # Keyword similarity
            if current_keywords:
                shared_count = sum(1 for keyword in current_keywords if keyword in article_text)
                scores['keyword_similarity'] = shared_count / len(current_keywords)
            
            # Topic similarity
            if current_topic:
                topic_keywords_map = {
                    'bone health': ['bone', 'skeletal', 'osteo'],
                    'muscle': ['muscle', 'muscular', 'atrophy'],
                    'cardiovascular': ['cardiovascular', 'heart', 'cardiac'],
                    'immune': ['immune', 'immunity', 'antibody'],
                    'cellular': ['cell', 'cellular', 'molecular'],
                    'genetics': ['gene', 'genetic', 'DNA'],
                    'radiation': ['radiation', 'cosmic'],
                    'animal': ['mice', 'mouse', 'rat'],
                    'spaceflight': ['spaceflight', 'space', 'mission'],
                    'microgravity': ['microgravity', 'weightless']
                }
                
                for topic_key, topic_words in topic_keywords_map.items():
                    if topic_key in current_topic:
                        topic_matches = sum(1 for word in topic_words if word in article_text)
                        scores['topic_similarity'] = min(topic_matches / len(topic_words), 1.0)
                        break
            
            # Diversity bonus
            if 0.3 < text_similarity < 0.8:
                scores['diversity_bonus'] = 0.2
            
        except Exception as e:
            print(f"Scoring error: {e}")
        
        return scores
    
    def generate_recommendation_reason(self, scores):
        """Generate recommendation reason"""
        reasons = []
        
        if scores['text_similarity'] > 0.7:
            reasons.append("Very similar content")
        elif scores['text_similarity'] > 0.5:
            reasons.append("Similar content")
        
        if scores['keyword_similarity'] > 0.5:
            reasons.append("Shared keywords")
        
        if scores['topic_similarity'] > 0.3:
            reasons.append("Related topic")
        
        if scores['diversity_bonus'] > 0:
            reasons.append("Different perspective")
        
        return " | ".join(reasons) if reasons else "Related article"
    
    def analyze_content(self, text, sections):
        """Analyze article content"""
        try:
            analysis = {
                'word_count': len(text.split()),
                'complexity': 'Medium',
                'research_type': 'Experimental Study',
                'key_findings': [],
                'sections_detected': len([s for s in sections.values() if s.strip()]),
                'estimated_read_time': max(1, len(text.split()) // 200)
            }
            
            text_lower = text.lower()
            if any(word in text_lower for word in ['review', 'overview', 'survey']):
                analysis['research_type'] = 'Review Study'
            elif any(word in text_lower for word in ['method', 'protocol', 'technique']):
                analysis['research_type'] = 'Methodological Study'
            
            if analysis['word_count'] > 8000:
                analysis['complexity'] = 'High'
            elif analysis['word_count'] < 3000:
                analysis['complexity'] = 'Low'
            
            # Extract key findings
            results_section = sections.get('results', '')
            if results_section:
                sentences = results_section.split('.')
                key_findings = []
                for sentence in sentences[:3]:
                    sentence = sentence.strip()
                    if any(word in sentence.lower() for word in [
                        'significant', 'increased', 'decreased', 'showed', 'found', 'observed'
                    ]):
                        if len(sentence) > 20:
                            key_findings.append(sentence[:120] + "...")
                
                analysis['key_findings'] = key_findings[:3]
            
            return analysis
        except:
            return {'word_count': 0, 'complexity': 'Unknown'}
    
    def reset_search_button(self):
        """Reset search button state"""
        self.search_button.config(text="🚀 Search", state='normal')
        self.status_label.config(text="✅ AI Engine Ready - Search enabled!")
    
    def show_no_results(self, query):
        """Show no results message"""
        self.reset_search_button()
        messagebox.showinfo("No Results", f"No articles found for '{query}'. Try different keywords.")
    
    def display_article(self, ai_result, query):
        """Display article analysis results"""
        if ai_result['status'] != 'success':
            self.show_error(ai_result.get('error', 'Unknown error'))
            return
        
        self.current_article = ai_result
        self.reset_search_button()
        
        # Clear scrollable frame
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        
        # Article header
        header_frame = tk.Frame(self.scrollable_frame, bg=self.colors['white'], relief=tk.RAISED, bd=2)
        header_frame.pack(fill=tk.X, padx=10, pady=10, ipady=20)
        
        title_label = tk.Label(header_frame,
                             text=ai_result['title'][:100] + ('...' if len(ai_result['title']) > 100 else ''),
                             font=('Segoe UI', 16, 'bold'),
                             fg=self.colors['primary_blue'],
                             bg=self.colors['white'],
                             wraplength=1200,
                             justify=tk.LEFT)
        title_label.pack(anchor='w', padx=20, pady=(10, 5))
        
        # Article metadata
        metadata_frame = tk.Frame(header_frame, bg=self.colors['white'])
        metadata_frame.pack(fill=tk.X, padx=20, pady=(0, 10))
        
        authors = str(ai_result.get('authors', 'Unknown'))[:100]
        topic = ai_result['topic']['name']
        confidence = ai_result['topic']['confidence']
        
        metadata_text = f"Authors: {authors} | Topic: {topic} ({confidence:.1%} confidence) | Word Count: {ai_result.get('content_analysis', {}).get('word_count', 0):,}"
        
        metadata_label = tk.Label(metadata_frame,
                                text=metadata_text,
                                font=('Segoe UI', 10),
                                fg=self.colors['dark_gray'],
                                bg=self.colors['white'],
                                wraplength=1200,
                                justify=tk.LEFT)
        metadata_label.pack(anchor='w')
        
        # Summaries section
        self.create_summaries_section(ai_result['summaries'])
        
        # Keywords section
        self.create_keywords_section(ai_result['keywords'])
        
        # Content analysis section
        self.create_content_analysis_section(ai_result['content_analysis'])
        
        # Full text section
        self.create_full_text_section(ai_result['full_text'])
        
        # Similar articles section
        self.create_similar_articles_section(ai_result['similar_articles'])
        
        # Show article screen
        self.show_article_screen()
    
    def create_summaries_section(self, summaries):
        """Create beautiful summaries section"""
        summaries_frame = tk.Frame(self.scrollable_frame, bg=self.colors['white'], relief=tk.RAISED, bd=2)
        summaries_frame.pack(fill=tk.X, padx=10, pady=10, ipady=15)
        
        title_label = tk.Label(summaries_frame,
                             text="📝 Article Summaries",
                             font=('Segoe UI', 14, 'bold'),
                             fg=self.colors['primary_blue'],
                             bg=self.colors['white'])
        title_label.pack(anchor='w', padx=20, pady=(10, 15))
        
        # Create tabs for summaries
        summary_notebook = ttk.Notebook(summaries_frame)
        summary_notebook.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 10))
        
        # TL;DR Tab
        tldr_frame = ttk.Frame(summary_notebook)
        summary_notebook.add(tldr_frame, text="🔸 TL;DR")
        
        tldr_text = scrolledtext.ScrolledText(tldr_frame, 
                                            height=4, 
                                            wrap=tk.WORD,
                                            font=('Segoe UI', 11),
                                            bg=self.colors['light_blue'],
                                            fg=self.colors['text_dark'],
                                            relief=tk.FLAT)
        tldr_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        tldr_text.insert('1.0', summaries['tldr'])
        tldr_text.config(state=tk.DISABLED)
        
        # Medium Tab
        medium_frame = ttk.Frame(summary_notebook)
        summary_notebook.add(medium_frame, text="🔸 Medium")
        
        medium_text = scrolledtext.ScrolledText(medium_frame, 
                                              height=6, 
                                              wrap=tk.WORD,
                                              font=('Segoe UI', 11),
                                              bg=self.colors['light_blue'],
                                              fg=self.colors['text_dark'],
                                              relief=tk.FLAT)
        medium_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        medium_text.insert('1.0', summaries['medium'])
        medium_text.config(state=tk.DISABLED)
        
        # Detailed Tab
        detailed_frame = ttk.Frame(summary_notebook)
        summary_notebook.add(detailed_frame, text="🔸 Detailed")
        
        detailed_text = scrolledtext.ScrolledText(detailed_frame, 
                                                height=8, 
                                                wrap=tk.WORD,
                                                font=('Segoe UI', 11),
                                                bg=self.colors['light_blue'],
                                                fg=self.colors['text_dark'],
                                                relief=tk.FLAT)
        detailed_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        detailed_text.insert('1.0', summaries['detailed'])
        detailed_text.config(state=tk.DISABLED)
    
    def create_keywords_section(self, keywords):
        """Create keywords section with clickable keywords"""
        keywords_frame = tk.Frame(self.scrollable_frame, bg=self.colors['white'], relief=tk.RAISED, bd=2)
        keywords_frame.pack(fill=tk.X, padx=10, pady=10, ipady=15)
        
        title_label = tk.Label(keywords_frame,
                             text="🏷️ Keywords & Topics",
                             font=('Segoe UI', 14, 'bold'),
                             fg=self.colors['primary_blue'],
                             bg=self.colors['white'])
        title_label.pack(anchor='w', padx=20, pady=(10, 15))
        
        # Keywords container
        keywords_container = tk.Frame(keywords_frame, bg=self.colors['white'])
        keywords_container.pack(fill=tk.X, padx=20, pady=(0, 10))
        
        row_frame = None
        for i, keyword_data in enumerate(keywords[:10]):
            if i % 5 == 0:  # New row every 5 keywords
                row_frame = tk.Frame(keywords_container, bg=self.colors['white'])
                row_frame.pack(fill=tk.X, pady=2)
            
            keyword = keyword_data['keyword']
            score = keyword_data['final_score']
            
            # Color based on relevance
            if keyword_data.get('is_space_biology', False):
                bg_color = self.colors['accent_orange']
                fg_color = self.colors['white']
            else:
                bg_color = self.colors['secondary_blue']
                fg_color = self.colors['white']
            
            keyword_btn = tk.Button(row_frame,
                                  text=f"{keyword} ({score:.2f})",
                                  font=('Segoe UI', 9, 'bold'),
                                  bg=bg_color,
                                  fg=fg_color,
                                  relief=tk.FLAT,
                                  padx=8,
                                  pady=4,
                                  cursor='hand2',
                                  command=lambda k=keyword: self.search_keyword(k))
            keyword_btn.pack(side=tk.LEFT, padx=2, pady=2)
    
    def create_content_analysis_section(self, content_analysis):
        """Create content analysis section"""
        analysis_frame = tk.Frame(self.scrollable_frame, bg=self.colors['white'], relief=tk.RAISED, bd=2)
        analysis_frame.pack(fill=tk.X, padx=10, pady=10, ipady=15)
        
        title_label = tk.Label(analysis_frame,
                             text="📊 Content Analysis",
                             font=('Segoe UI', 14, 'bold'),
                             fg=self.colors['primary_blue'],
                             bg=self.colors['white'])
        title_label.pack(anchor='w', padx=20, pady=(10, 15))
        
        # Analysis info
        info_frame = tk.Frame(analysis_frame, bg=self.colors['light_blue'], relief=tk.FLAT, bd=1)
        info_frame.pack(fill=tk.X, padx=20, pady=(0, 10), ipady=10)
        
        word_count = content_analysis.get('word_count', 0)
        complexity = content_analysis.get('complexity', 'Unknown')
        research_type = content_analysis.get('research_type', 'Unknown')
        read_time = content_analysis.get('estimated_read_time', 0)
        
        info_text = f"📖 Word Count: {word_count:,}  |  🎯 Complexity: {complexity}  |  🔬 Type: {research_type}  |  ⏱️ Read Time: {read_time} min"
        
        info_label = tk.Label(info_frame,
                            text=info_text,
                            font=('Segoe UI', 11),
                            fg=self.colors['text_dark'],
                            bg=self.colors['light_blue'])
        info_label.pack(padx=10)
        
        # Key findings
        findings = content_analysis.get('key_findings', [])
        if findings:
            findings_label = tk.Label(analysis_frame,
                                    text="🔍 Key Findings:",
                                    font=('Segoe UI', 12, 'bold'),
                                    fg=self.colors['primary_blue'],
                                    bg=self.colors['white'])
            findings_label.pack(anchor='w', padx=20, pady=(5, 5))
            
            for finding in findings:
                finding_label = tk.Label(analysis_frame,
                                       text=f"• {finding}",
                                       font=('Segoe UI', 10),
                                       fg=self.colors['text_dark'],
                                       bg=self.colors['white'],
                                       wraplength=1200,
                                       justify=tk.LEFT)
                finding_label.pack(anchor='w', padx=40, pady=2)
    
    def create_full_text_section(self, full_text):
        """Create full text section"""
        text_frame = tk.Frame(self.scrollable_frame, bg=self.colors['white'], relief=tk.RAISED, bd=2)
        text_frame.pack(fill=tk.X, padx=10, pady=10, ipady=15)
        
        # Collapsible full text
        self.text_visible = tk.BooleanVar()
        
        def toggle_text():
            if self.text_visible.get():
                full_text_widget.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 10))
                toggle_btn.config(text="🔼 Hide Full Text")
            else:
                full_text_widget.pack_forget()
                toggle_btn.config(text="🔽 Show Full Text")
        
        toggle_btn = tk.Button(text_frame,
                             text="🔽 Show Full Text",
                             font=('Segoe UI', 12, 'bold'),
                             bg=self.colors['secondary_blue'],
                             fg=self.colors['white'],
                             relief=tk.FLAT,
                             padx=15,
                             pady=8,
                             cursor='hand2',
                             command=lambda: [self.text_visible.set(not self.text_visible.get()), toggle_text()])
        toggle_btn.pack(padx=20, pady=10)
        
        full_text_widget = scrolledtext.ScrolledText(text_frame,
                                                   height=20,
                                                   wrap=tk.WORD,
                                                   font=('Segoe UI', 10),
                                                   bg=self.colors['light_gray'],
                                                   fg=self.colors['text_dark'],
                                                   relief=tk.FLAT)
        full_text_widget.insert('1.0', full_text[:5000] + ('\n\n...[Text truncated for display]' if len(full_text) > 5000 else ''))
        full_text_widget.config(state=tk.DISABLED)
    
    def create_similar_articles_section(self, similar_articles):
        """Create similar articles section"""
        if not similar_articles:
            return
        
        similar_frame = tk.Frame(self.scrollable_frame, bg=self.colors['white'], relief=tk.RAISED, bd=2)
        similar_frame.pack(fill=tk.X, padx=10, pady=10, ipady=15)
        
        title_label = tk.Label(similar_frame,
                             text="🔗 Similar Articles (Click to explore)",
                             font=('Segoe UI', 14, 'bold'),
                             fg=self.colors['primary_blue'],
                             bg=self.colors['white'])
        title_label.pack(anchor='w', padx=20, pady=(10, 15))
        
        for i, article in enumerate(similar_articles):
            article_frame = tk.Frame(similar_frame, bg=self.colors['light_blue'], relief=tk.RAISED, bd=1)
            article_frame.pack(fill=tk.X, padx=20, pady=5, ipady=10)
            
            # Make it clickable
            def on_click(article_id=article['article_id']):
                self.load_article_by_id(article_id)
            
            article_frame.bind("<Button-1>", lambda e, article_id=article['article_id']: self.load_article_by_id(article_id))
            
            title_btn = tk.Button(article_frame,
                                text=f"📄 {article['title'][:80]}{'...' if len(article['title']) > 80 else ''}",
                                font=('Segoe UI', 11, 'bold'),
                                fg=self.colors['primary_blue'],
                                bg=self.colors['light_blue'],
                                relief=tk.FLAT,
                                anchor='w',
                                cursor='hand2',
                                command=lambda article_id=article['article_id']: self.load_article_by_id(article_id))
            title_btn.pack(fill=tk.X, padx=10, pady=(5, 2))
            
            reason_label = tk.Label(article_frame,
                                  text=f"Similarity: {article['similarity_score']:.2f} | {article['recommendation_reason']}",
                                  font=('Segoe UI', 9),
                                  fg=self.colors['dark_gray'],
                                  bg=self.colors['light_blue'])
            reason_label.pack(anchor='w', padx=10, pady=(0, 2))
            
            abstract_label = tk.Label(article_frame,
                                    text=article['abstract'],
                                    font=('Segoe UI', 9),
                                    fg=self.colors['text_dark'],
                                    bg=self.colors['light_blue'],
                                    wraplength=1100,
                                    justify=tk.LEFT)
            abstract_label.pack(anchor='w', padx=10, pady=(0, 5))
    
    def search_keyword(self, keyword):
        """Search for a specific keyword"""
        self.search_var.set(keyword)
        self.show_home_screen()
        self.root.after(100, self.perform_search)  # Small delay to ensure UI updates
    
    def load_article_by_id(self, article_id):
        """Load a specific article by ID"""
        if self.articles_df is None:
            messagebox.showerror("Error", "Articles database not loaded")
            return
        
        try:
            article_row = self.articles_df[self.articles_df['article_id'] == article_id]
            
            if len(article_row) == 0:
                messagebox.showerror("Error", f"Article {article_id} not found")
                return
            
            article_data = article_row.iloc[0].to_dict()
            
            # Show loading status
            self.status_label.config(text="🔄 Loading article...")
            
            # Process article in background
            threading.Thread(target=self._load_article_thread, args=(article_data,), daemon=True).start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load article: {str(e)}")
    
    def _load_article_thread(self, article_data):
        """Load article in background thread"""
        try:
            ai_result = self.process_article_with_ai(article_data)
            self.root.after(0, lambda: self.display_article(ai_result, ""))
        except Exception as e:
            self.root.after(0, lambda: self.show_error(f"Failed to process article: {str(e)}"))
    
    def _on_mousewheel(self, event):
        """Handle mouse wheel scrolling"""
        try:
            self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        except:
            pass
    
    def run(self):
        """Start the application"""
        self.root.mainloop()

def main():
    """Main function to start the application"""
    print("🚀 Starting Space Biology Knowledge Engine GUI...")
    
    try:
        app = SpaceBiologyGUI()
        app.run()
    except Exception as e:
        print(f"❌ Failed to start application: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


    def get_summarizer(self, prefer='falcons'):
        """Return a summarization pipeline. prefer='falcons' (fast) or 'heavy' (BART/T5)."""
        if not hasattr(self, 'ai_models'):
            self.ai_models = {}
        if prefer == 'falcons':
            if 'summarizer_falcons' not in self.ai_models:
                try:
                    from transformers import pipeline
                    print('Loading Falconsai summarizer (fast).')
                    self.ai_models['summarizer_falcons'] = pipeline('summarization', model='Falconsai/text_summarization', device=-1)
                except Exception as e:
                    print('Falcons summarizer load failed:', e)
                    self.ai_models['summarizer_falcons'] = None
            return self.ai_models.get('summarizer_falcons')
        else:
            if 'summarizer_heavy' not in self.ai_models:
                try:
                    from transformers import pipeline
                    model_name = getattr(self, 'preferred_heavy_summarizer', 'facebook/bart-large-cnn')
                    print(f'Loading heavy summarizer: {model_name}')
                    self.ai_models['summarizer_heavy'] = pipeline('summarization', model=model_name, device=-1)
                except Exception as e:
                    print('Heavy summarizer load failed:', e)
                    self.ai_models['summarizer_heavy'] = None
            return self.ai_models.get('summarizer_heavy')

    