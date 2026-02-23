import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import ctypes

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

class MLToolkit:
    def __init__(self, root):
        self.root = root
        self.root.title("General Machine Learning Toolkit")
        self.root.geometry("1300x850")
        
        self.colors = {
            'bg_dark': '#121212',
            'bg_medium': '#181818',
            'bg_light': '#282828',
            'purple': "#F79FFF",
            'pink': '#FF006E',
            'text_white': '#FFFFFF',
            'text_gray': '#B3B3B3',
            'hover': '#2A2A2A',
            'input_bg': '#333333' 
        }
        
        self.root.configure(bg=self.colors['bg_dark'])
        
        # Veri Saklama
        self.dataset = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.trained_models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
        # Arayüz Değişkenleri
        self.normalization_var = tk.StringVar(value="StandardScaler")
        self.use_onehot_var = tk.BooleanVar(value=True)
        self.split_ratio_var = tk.DoubleVar(value=0.8)
        self.model_vars = {
            'Perceptron': tk.BooleanVar(value=True),
            'MLP (Backpropagation)': tk.BooleanVar(value=True),
            'Decision Tree': tk.BooleanVar(value=True)
        }
        self.hidden_layers_var = tk.IntVar(value=2)
        self.neuron_entries = []
        
        self.create_widgets()
        
    def create_widgets(self):
        # --- HEADER ---
        header_frame = tk.Frame(self.root, bg=self.colors['bg_dark'], height=50)
        header_frame.pack(fill=tk.X, pady=(0, 5))
        
        title_label = tk.Label(
            header_frame, text=" MACHINE LEARNING TOOLKIT", 
            font=('Segoe UI', 20, 'bold'), bg=self.colors['bg_dark'], fg=self.colors['purple']
        )
        title_label.pack(pady=10)
        
        # --- ANA GÖVDE ---
        main_container = tk.Frame(self.root, bg=self.colors['bg_dark'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # --- SOL PANEL ---
        left_outer = tk.Frame(main_container, bg=self.colors['bg_medium'], width=380)
        left_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_outer.pack_propagate(False)
        
        # Canvas ve Scrollbar
        self.left_canvas = tk.Canvas(left_outer, bg=self.colors['bg_medium'], highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(left_outer, orient="vertical", command=self.left_canvas.yview)
        
        self.left_scrollable_frame = tk.Frame(self.left_canvas, bg=self.colors['bg_medium'])
        self.left_scrollable_frame.bind(
            "<Configure>",
            lambda e: self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"))
        )
        
        self.left_canvas.create_window((0, 0), window=self.left_scrollable_frame, anchor="nw", width=360)
        self.left_canvas.configure(yscrollcommand=self.scrollbar.set)
        
        self.left_canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.left_canvas.bind_all("<MouseWheel>", lambda e: self.left_canvas.yview_scroll(int(-1*(e.delta/120)), "units"))

        # --- SAĞ PANEL ---
        right_panel = tk.Frame(main_container, bg=self.colors['bg_medium'])
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # === SOL PANEL İÇERİK ===
        self.create_section(self.left_scrollable_frame, "📁 DATASET", self.create_dataset_section)
        self.create_section(self.left_scrollable_frame, "⚙️ PREPROCESSING", self.create_preprocessing_section)
        self.create_section(self.left_scrollable_frame, "📊 DATA SPLIT", self.create_split_section)
        self.create_section(self.left_scrollable_frame, "🧠 MODELS", self.create_model_section)
        self.create_section(self.left_scrollable_frame, "🔧 MLP CONFIG", self.create_mlp_config_section)
        self.create_action_buttons(self.left_scrollable_frame)
        
        # === SAĞ PANEL İÇERİK ===
        results_header = tk.Label(
            right_panel, text="📈 RESULTS & ANALYTICS", font=('Segoe UI', 12, 'bold'),
            bg=self.colors['bg_medium'], fg=self.colors['text_white']
        )
        results_header.pack(pady=10)
        
        self.notebook = ttk.Notebook(right_panel)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Sekmeler
        self.metrics_frame = tk.Frame(self.notebook, bg=self.colors['bg_light'])
        self.notebook.add(self.metrics_frame, text='📊 Metrics')
        
        self.metrics_text = scrolledtext.ScrolledText(
            self.metrics_frame, wrap=tk.WORD, font=('Consolas', 10),
            bg=self.colors['bg_light'], fg=self.colors['text_white'],
            insertbackground=self.colors['purple']
        )
        self.metrics_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.confusion_frame = tk.Frame(self.notebook, bg=self.colors['bg_light'])
        self.notebook.add(self.confusion_frame, text='🎯 Confusion Matrix')
        
        self.info_frame = tk.Frame(self.notebook, bg=self.colors['bg_light'])
        self.notebook.add(self.info_frame, text='📂 Dataset Info')
        
        self.info_text = scrolledtext.ScrolledText(
            self.info_frame, wrap=tk.WORD, font=('Consolas', 10),
            bg=self.colors['bg_light'], fg=self.colors['text_white']
        )
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.status_bar = tk.Label(
            self.root, text="Ready.", bd=0, relief=tk.FLAT,
            anchor=tk.W, font=('Segoe UI', 9), bg=self.colors['bg_medium'],
            fg=self.colors['text_gray'], padx=10, pady=5
        )
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    # --- YARDIMCI FONKSİYONLAR ---
    def create_section(self, parent, title, content_creator):
        section_frame = tk.Frame(parent, bg=self.colors['bg_light'])
        section_frame.pack(fill=tk.X, padx=5, pady=5)
        
        tk.Label(
            section_frame, text=title, font=('Segoe UI', 9, 'bold'),
            bg=self.colors['bg_light'], fg=self.colors['pink'], anchor=tk.W
        ).pack(fill=tk.X, padx=10, pady=(8, 4))
        
        content_frame = tk.Frame(section_frame, bg=self.colors['bg_light'])
        content_frame.pack(fill=tk.X, padx=10, pady=(0, 8))
        content_creator(content_frame)

    def create_dataset_section(self, parent):
        tk.Button(
            parent, text="📂 Upload CSV", command=self.upload_dataset,
            bg=self.colors['purple'], fg=self.colors['bg_dark'],
            font=('Segoe UI', 9, 'bold'), relief=tk.FLAT, padx=10, pady=5
        ).pack(pady=2)
        
        self.dataset_label = tk.Label(
            parent, text="No dataset", font=('Segoe UI', 8),
            bg=self.colors['bg_light'], fg=self.colors['text_gray']
        )
        self.dataset_label.pack(pady=2)

    def create_preprocessing_section(self, parent):
        for option in ["None", "StandardScaler", "MinMaxScaler"]:
            tk.Radiobutton(
                parent, text=option, variable=self.normalization_var, value=option,
                bg=self.colors['bg_light'], fg=self.colors['text_gray'],
                selectcolor=self.colors['bg_dark'], activebackground=self.colors['bg_light'],
                font=('Segoe UI', 8)
            ).pack(anchor=tk.W)
        
        tk.Checkbutton(
            parent, text="Apply One-Hot Encoding", variable=self.use_onehot_var,
            bg=self.colors['bg_light'], fg=self.colors['text_white'],
            selectcolor=self.colors['bg_dark'], activebackground=self.colors['bg_light'],
            font=('Segoe UI', 8)
        ).pack(anchor=tk.W, pady=(5,0))

    def create_split_section(self, parent):
        self.split_label = tk.Label(
            parent, text=f"Train: {int(self.split_ratio_var.get()*100)}%",
            font=('Segoe UI', 8), bg=self.colors['bg_light'], fg=self.colors['text_white']
        )
        self.split_label.pack()
        
        tk.Scale(
            parent, from_=0.5, to=0.9, resolution=0.05, orient=tk.HORIZONTAL,
            variable=self.split_ratio_var, bg=self.colors['bg_light'],
            fg=self.colors['text_white'], troughcolor=self.colors['bg_dark'],
            highlightthickness=0, command=self.update_split_label
        ).pack(fill=tk.X)

    def update_split_label(self, val):
        self.split_label.config(text=f"Train: {int(float(val)*100)}% | Test: {int((1-float(val))*100)}%")

    def create_model_section(self, parent):
        for model_name, var in self.model_vars.items():
            tk.Checkbutton(
                parent, text=model_name, variable=var, bg=self.colors['bg_light'],
                fg=self.colors['text_white'], selectcolor=self.colors['bg_dark'],
                activebackground=self.colors['bg_light'], font=('Segoe UI', 8, 'bold')
            ).pack(anchor=tk.W)

    def create_mlp_config_section(self, parent):
        # Ayarlar satırı (Label ve Spinbox yanyana)
        config_row = tk.Frame(parent, bg=self.colors['bg_light'])
        config_row.pack(fill=tk.X, pady=(0, 5))
        
        tk.Label(
            config_row, text="Hidden Layers:", font=('Segoe UI', 8), 
            bg=self.colors['bg_light'], fg=self.colors['text_white']
        ).pack(side=tk.LEFT)
        
       
        sbox = tk.Spinbox(
            config_row, from_=1, to=10, textvariable=self.hidden_layers_var, 
            width=5, command=self.update_neuron_inputs,
            bg=self.colors['input_bg'], fg='white', buttonbackground=self.colors['purple']
        )
        sbox.pack(side=tk.LEFT, padx=10)
        
        # Nöron girişlerinin 
        self.neurons_frame = tk.Frame(parent, bg=self.colors['bg_light'])
        self.neurons_frame.pack(fill=tk.X)
        
        self.update_neuron_inputs()

    def update_neuron_inputs(self):
        # Eski girişleri temizle
        for w in self.neurons_frame.winfo_children(): w.destroy()
        self.neuron_entries = []
        
        default_neurons = [100, 50, 25, 15, 10, 10, 10, 10, 10, 10]
        num_layers = self.hidden_layers_var.get()
        
        
        for i in range(num_layers):
            row = i // 2  # 0, 0, 1, 1, 2, 2...
            col = i % 2   # 0, 1, 0, 1...
            
            f = tk.Frame(self.neurons_frame, bg=self.colors['bg_light'])
            f.grid(row=row, column=col, sticky="w", padx=2, pady=2)
            
            tk.Label(
                f, text=f"L{i+1}:", font=('Segoe UI', 8), 
                bg=self.colors['bg_light'], fg=self.colors['text_gray'], width=3
            ).pack(side=tk.LEFT)
            
            e = tk.Entry(
                f, width=6, bg=self.colors['input_bg'], fg='white', 
                insertbackground=self.colors['purple'], relief=tk.FLAT
            )
            # Varsayılan değer
            val = default_neurons[i] if i < len(default_neurons) else 10
            e.insert(0, str(val))
            e.pack(side=tk.LEFT)
            
            self.neuron_entries.append(e)

    def get_mlp_architecture(self):
        try: return tuple(int(e.get()) for e in self.neuron_entries)
        except: return None

    def create_action_buttons(self, parent):
        btn_frame = tk.Frame(parent, bg=self.colors['bg_medium'])
        btn_frame.pack(fill=tk.X, padx=5, pady=10)
        
        tk.Button(
            btn_frame, text="🚀 TRAIN", command=self.train_models,
            bg=self.colors['purple'], fg=self.colors['bg_dark'],
            font=('Segoe UI', 10, 'bold'), cursor='hand2', relief=tk.FLAT, pady=8
        ).pack(fill=tk.X, pady=2)
        
        tk.Button(
            btn_frame, text="🔄 RESET", command=self.reset_all,
            bg=self.colors['bg_light'], fg=self.colors['text_gray'],
            font=('Segoe UI', 8), cursor='hand2', relief=tk.FLAT, pady=5
        ).pack(fill=tk.X, pady=2)

    # --- MANTIK KISMI ---
    def upload_dataset(self):
        try:
            path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
            if not path: return
            try: self.dataset = pd.read_csv(path, sep=None, engine='python')
            except: self.dataset = pd.read_csv(path, sep=';')
            
            if self.dataset.shape[1] < 2:
                messagebox.showerror("Error", "Check CSV delimiter.")
                return

            self.dataset_label.config(text=f"✓ Loaded: {self.dataset.shape[0]} rows", fg=self.colors['purple'])
            self.display_info()
            messagebox.showinfo("Success", "Dataset Loaded!")
        except Exception as e: messagebox.showerror("Error", str(e))

    def display_info(self):
        if self.dataset is None: return
        info = f"Rows: {self.dataset.shape[0]}, Cols: {self.dataset.shape[1]}\n\nColumns:\n"
        for c in self.dataset.columns: info += f"- {c} ({self.dataset[c].dtype})\n"
        info += "\nPreview:\n" + self.dataset.head().to_string()
        self.info_text.delete(1.0, tk.END); self.info_text.insert(1.0, info)

    def preprocess(self):
        if self.dataset is None: return False
        try:
            self.X = self.dataset.iloc[:, :-1].copy()
            self.y = self.dataset.iloc[:, -1].copy()
            
            cats = self.X.select_dtypes(include=['object']).columns
            if len(cats) > 0 and self.use_onehot_var.get():
                self.X = pd.get_dummies(self.X, columns=cats, drop_first=True)
            
            self.X = self.X.fillna(self.X.mean(numeric_only=True))
            
            if self.normalization_var.get() == "StandardScaler":
                self.X = pd.DataFrame(StandardScaler().fit_transform(self.X), columns=self.X.columns)
            elif self.normalization_var.get() == "MinMaxScaler":
                self.X = pd.DataFrame(MinMaxScaler().fit_transform(self.X), columns=self.X.columns)
            
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X, self.y, test_size=(1-self.split_ratio_var.get()), random_state=42
            )
            return True
        except Exception as e:
            messagebox.showerror("Preprocessing Error", str(e))
            return False

    def train_models(self):
        if not self.preprocess(): return
        self.status_bar.config(text="Training...")
        self.root.update()
        self.trained_models = {}; self.results = {}
        
        try:
            if self.model_vars['Perceptron'].get():
                self.eval_model('Perceptron', Perceptron(random_state=42))
            if self.model_vars['Decision Tree'].get():
                self.eval_model('Decision Tree', DecisionTreeClassifier(random_state=42))
            if self.model_vars['MLP (Backpropagation)'].get():
                arch = self.get_mlp_architecture()
                if arch: self.eval_model(f'MLP {arch}', MLPClassifier(hidden_layer_sizes=arch, max_iter=500, random_state=42))
            
            self.show_results()
            self.status_bar.config(text="Training Complete.")
        except Exception as e: messagebox.showerror("Training Error", str(e))

    def eval_model(self, name, model):
        model.fit(self.X_train, self.y_train)
        preds = model.predict(self.X_test)
        avg = 'weighted' if len(np.unique(self.y)) > 2 else 'binary'
        self.results[name] = {
            'accuracy': accuracy_score(self.y_test, preds),
            'precision': precision_score(self.y_test, preds, average=avg, zero_division=0),
            'recall': recall_score(self.y_test, preds, average=avg, zero_division=0),
            'f1': f1_score(self.y_test, preds, average=avg, zero_division=0),
            'cm': confusion_matrix(self.y_test, preds)
        }
        self.trained_models[name] = model

    def show_results(self):
        txt = f"{'Model':<20} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8}\n" + "-"*60 + "\n"
        best_acc = 0
        for name, r in self.results.items():
            txt += f"{name:<20} {r['accuracy']:.2f}     {r['precision']:.2f}     {r['recall']:.2f}     {r['f1']:.2f}\n"
            if r['accuracy'] > best_acc: best_acc = r['accuracy']; self.best_model_name = name
        
        txt += f"\nBest Model: {self.best_model_name} ({best_acc:.2%})"
        self.metrics_text.delete(1.0, tk.END); self.metrics_text.insert(1.0, txt)
        
        for w in self.confusion_frame.winfo_children(): w.destroy()
        
        canvas = tk.Canvas(self.confusion_frame, bg=self.colors['bg_light'])
        sb = ttk.Scrollbar(self.confusion_frame, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=self.colors['bg_light'])
        
        scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0,0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        for name, r in self.results.items():
            fig, ax = plt.subplots(figsize=(5, 4), facecolor=self.colors['bg_light'])
            sns.heatmap(r['cm'], annot=True, fmt='d', cmap='RdPu', ax=ax)
            ax.set_title(name, color='white'); ax.tick_params(colors='white', labelcolor='white')
            cbar = ax.collections[0].colorbar
            cbar.ax.yaxis.set_tick_params(color='white')
            plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
            
            FigureCanvasTkAgg(fig, master=scroll_frame).get_tk_widget().pack(pady=10, padx=10)
            plt.close(fig)

    def reset_all(self):
        self.dataset = None; self.results = {}
        self.metrics_text.delete(1.0, tk.END); self.info_text.delete(1.0, tk.END)
        self.dataset_label.config(text="No dataset")
        for w in self.confusion_frame.winfo_children(): w.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = MLToolkit(root)
    root.mainloop()