from tkinter import *
import tkinter
import tkinter as tk
from tkinter import messagebox, filedialog, simpledialog

from PIL import Image, ImageTk
import sqlite3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from joblib import dump, load

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import Pipeline


# ------------------ Database Setup ------------------
DB_NAME = "users.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    # Create tables for admin and user if they don't exist
    c.execute("""CREATE TABLE IF NOT EXISTS admins (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE,
                    password TEXT
                )""")
    c.execute("""CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE,
                    password TEXT
                )""")
    conn.commit()
    conn.close()

init_db()


# Setting up directories
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok = True)

# ------------------ Global Variables & Functions for ML ------------------
accuracy = []
precision = []
recall = []
fscore = []

labels = ['Ramnit', 'Lollipop', 'Kelihos_ver3', 'Vundo', 'Simda', 'Tracur', 'Kelihos_ver1', 'Obfuscator.ACY', 'Gatak']


def load_dataset():
    """Load the dataset from a CSV file selected via file dialog."""
    filepath = filedialog.askopenfilename(
        initialdir=".",
        title="Select CSV File",
        filetypes=(("CSV files", "*.csv"), ("All files", "*.*"))
    )
    if filepath:
        return pd.read_csv(filepath)
    else:
        print("No file selected.")
        return None


def preprocess_data(df, is_train=True, label_encoders=None):
    # Drop unnamed columns
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    if is_train:
        label_encoders = {}

        # Encode all object columns
        for col in df.select_dtypes(include='object').columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le

        # Map class numbers to class names
        class_mapping = {
            1: "Ramnit",
            2: "Lollipop",
            3: "Kelihos_ver3",
            4: "Vundo",
            5: "Simda",
            6: "Tracur",
            7: "Kelihos_ver1",
            8: "Obfuscator.ACY",
            9: "Gatak"
        }
        df["ClassName"] = df["Class"].map(class_mapping)

    else:
        if label_encoders:
            for col in df.select_dtypes(include='object').columns:
                if col in label_encoders:
                    le = label_encoders[col]
                    df[col] = le.transform(df[col].astype(str))
                else:
                    raise ValueError(f"Missing encoder for column: {col}")
        else:
            print("Warning: No label_encoders provided — skipping object column encoding.")

    # Fill missing values
    df = df.fillna(df.mean(numeric_only=True))

    if is_train:
        X = df.drop(columns=['Class', 'ClassName'])
        y = df['Class']
        return X, y, label_encoders
    else:
        return df



def perform_eda(X, y):
    df = X.copy()
    df['Class'] = y

    class_mapping = {
            1: "Ramnit",
            2: "Lollipop",
            3: "Kelihos_ver3",
            4: "Vundo",
            5: "Simda",
            6: "Tracur",
            7: "Kelihos_ver1",
            8: "Obfuscator.ACY",
            9: "Gatak"
    }

    df['ClassName'] = df['Class'].map(class_mapping)

    # Drop rows with missing ClassName just in case
    df = df.dropna(subset=['ClassName'])

   
    #plt.figure(figsize=(20, 12))

    # 1. Class distribution
    #plt.subplot(2, 3, 1)
    sns.countplot(x='ClassName', data=df, order=sorted(df['ClassName'].unique()))
    plt.xticks(rotation=45)
    plt.title("Malware Class Distribution")
    plt.xlabel("Malware Family")
    plt.ylabel("Count")
    plt.show()

    # 2. Boxplot: size_asm vs Class
    #plt.subplot(2, 3, 2)
    sns.boxplot(x='ClassName', y='size_asm', data=df)
    plt.xticks(rotation=45)
    plt.title("ASM File Size by Malware Class")
    plt.xlabel("Malware Family")
    plt.ylabel("Size of ASM File")
    plt.show()

    # 3. Correlation Heatmap (clean)
    #plt.subplot(2, 3, 3)
    corr = df.drop(columns=['ClassName']).corr()
    sns.heatmap(corr, cmap='coolwarm', center=0, cbar=True, linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.show()

    # 4. Barplot: Average line_count_asm by class
    #plt.subplot(2, 3, 4)
    avg_line_count = df.groupby('ClassName')['line_count_asm'].mean().sort_values()
    sns.barplot(x=avg_line_count.values, y=avg_line_count.index)
    plt.title("Average ASM Line Count per Malware Class")
    plt.xlabel("Average line_count_asm")
    plt.ylabel("Malware Class")
    plt.show()
    
    # 5. Stacked bar chart: Count of top 3 correlated features (binned) vs Class
    top_corr = corr['Class'].abs().sort_values(ascending=False)[1:4]
    top_feature = top_corr.index[0]

    #plt.subplot(2, 3, 5)
    df['binned_feature'] = pd.qcut(df[top_feature], q=4, labels=['Low', 'Medium', 'High', 'Very High'])
    stacked = pd.crosstab(df['binned_feature'], df['ClassName'])
    stacked.plot(kind='bar', stacked=True, colormap='tab20', ax=plt.gca())
    plt.title(f"{top_feature} Distribution across Malware Classes")
    plt.xlabel(f"{top_feature} (Binned)")
    plt.ylabel("Count")

    #plt.tight_layout()
    plt.show()


def train_test_splitdata(X, y,test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )



    return (
        X_train, X_test, y_train, y_test
    )


# Dataframes to store results
metrics_df = pd.DataFrame(columns=['Algorithm', 'Accuracy', 'Precision', 'Recall', 'F1-Score'])
class_report_df = pd.DataFrame()
class_performance_dfs = {}  # Dictionary to store dataframes for each class

if not os.path.exists('results'):
    os.makedirs('results')
    
    
def Calculate_Metrics(algorithm, predict, y_test,y_score, text_widget):
    global metrics_df, class_report_df, class_performance_dfs
    categories = labels
    
    # Calculate overall metrics
    a = accuracy_score(y_test, predict) * 100
    p = precision_score(y_test, predict, average='macro') * 100
    r = recall_score(y_test, predict, average='macro') * 100
    f = f1_score(y_test, predict, average='macro') * 100

    # Append to global lists
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    
    # Create metrics dataframe entry
    metrics_entry = pd.DataFrame({
        'Algorithm': [algorithm],
        'Accuracy': [a],
        'Precision': [p],
        'Recall': [r],
        'F1-Score': [f]
    })
    metrics_df = pd.concat([metrics_df, metrics_entry], ignore_index=True)
    
    # Console output  
    text_widget.insert(tk.END,algorithm+" Accuracy  :  "+str(a)+"\n")
    text_widget.insert(tk.END,algorithm+" Precision : "+str(p)+"\n")
    text_widget.insert(tk.END,algorithm+" Recall    : "+str(r)+"\n")
    text_widget.insert(tk.END,algorithm+" FScore    : "+str(f)+"\n")
    
    # Confusion matrix
    conf_matrix = confusion_matrix(y_test, predict)
    
    # Classification report
    CR = classification_report(y_test, predict, target_names=[str(c) for c in categories], output_dict=True)
    
    CR1 = classification_report(y_test, predict, target_names=[str(c) for c in categories])
    text_widget.insert(tk.END,algorithm+' Classification Report \n')
    text_widget.insert(tk.END,algorithm+ str(CR1) +"\n\n")
    
    # Classification report dataframe
    cr_df = pd.DataFrame(CR).transpose()
    cr_df['Algorithm'] = algorithm
    class_report_df = pd.concat([class_report_df, cr_df], ignore_index=False)
    
    # Class-specific performance dataframes
    for category in categories:
        class_entry = pd.DataFrame({
            'Algorithm': [algorithm],
            'Precision': [CR[str(category)]['precision'] * 100],
            'Recall': [CR[str(category)]['recall'] * 100],
            'F1-Score': [CR[str(category)]['f1-score'] * 100],
            'Support': [CR[str(category)]['support']]
        })
        
        if str(category) not in class_performance_dfs:
            class_performance_dfs[str(category)] = pd.DataFrame(columns=['Algorithm', 'Precision', 'Recall', 'F1-Score', 'Support'])
        
        class_performance_dfs[str(category)] = pd.concat([class_performance_dfs[str(category)], class_entry], ignore_index=True)
    
    # Plot and save confusion matrix
    plt.figure(figsize=(8, 8))
    ax = sns.heatmap(conf_matrix, xticklabels=categories, yticklabels=categories, annot=True, cmap="viridis", fmt="g")
    ax.set_ylim([0, len(categories)])
    plt.title(f"{algorithm} Confusion Matrix")
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.savefig(f"results/{algorithm.replace(' ', '_')}_confusion_matrix.png")
    plt.show()
    
    # ROC Curve Plot (if y_score is provided)
    if y_score is not None:
        y_test_bin = label_binarize(y_test, classes=range(len(categories)))  # Ensure label binarization
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(len(categories)):
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Plot all ROC curves
        plt.figure(figsize=(10, 8))
        for i in range(len(categories)):
            plt.plot(fpr[i], tpr[i], label=f'Class {categories[i]} (AUC = {roc_auc[i]:.2f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.title(f"{algorithm} ROC Curves (One-vs-Rest)")
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend(loc='lower right')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"results/{algorithm.replace(' ', '_')}_roc_curve.png")
        plt.show()


def train_svm(X_train, y_train, X_test, y_test, text_widget):
    model_path = os.path.join(MODEL_DIR, 'svm.joblib')

    if os.path.exists(model_path):
        model = load(model_path)
    else:
        model = SVC(probability=True)  # Needed for ROC AUC
        model.fit(X_train, y_train)
        dump(model, model_path)
    
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)
    return Calculate_Metrics("SVM Model", y_pred, y_test, y_score, text_widget)

def train_naive_bayes(X_train, y_train, X_test, y_test, text_widget):
    model_path = os.path.join(MODEL_DIR, 'naive_bayes.joblib')

    if os.path.exists(model_path):
        model = load(model_path)
    else:
        model = GaussianNB()
        model.fit(X_train, y_train)
        dump(model, model_path)
    
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)
    return Calculate_Metrics("GNB Model", y_pred, y_test, y_score, text_widget)


def train_multinomial_nb(X_train, y_train, X_test, y_test, text_widget):
    model_path = os.path.join(MODEL_DIR, 'multinomial_nb.joblib')

    if os.path.exists(model_path):
        model = load(model_path)
    else:
        model = MultinomialNB()
        model.fit(X_train, y_train)
        dump(model, model_path)

    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)
    return Calculate_Metrics("MNB Model", y_pred, y_test, y_score, text_widget)

def train_hybrid_gaussian_nb(X_train, y_train, X_test, y_test, text_widget):
    """Fixed Hybrid Model with proper error handling and output display"""

    model_path = os.path.join(MODEL_DIR, 'hybrid_gnb_smote.joblib')

    try:
        # text_widget.insert('end', "\n--- Hybrid Model Execution Started ---\n")

       
        if os.path.exists(model_path):
            os.remove(model_path)

       
        smote = SMOTE(k_neighbors=2, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

       # text_widget.insert('end', f"After SMOTE: {X_resampled.shape}\n")

        # ✅ Models
        base_model = DecisionTreeClassifier(max_depth=10, random_state=42)
        meta_model = GaussianNB()

        # ✅ STACK FIX
        model = StackingClassifier(
            estimators=[('dt', base_model)],
            final_estimator=meta_model,
            stack_method='predict_proba',   # 🔥 IMPORTANT
            cv=5
        )

        model.fit(X_resampled, y_resampled)

        dump(model, model_path)

        # ✅ Prediction
        y_pred = model.predict(X_test)

        # 🔥 SAFE PROBABILITY HANDLING
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)
        else:
            y_score = None
            text_widget.insert('end', "Warning: predict_proba not available\n")

        # ✅ OUTPUT WILL NOW SHOW
        return Calculate_Metrics("Hybrid GaussTree-Stack", y_pred, y_test, y_score, text_widget)

    except Exception as e:
        text_widget.insert('end', "\n❌ ERROR in Hybrid Model:\n")
        text_widget.insert('end', str(e) + "\n")


def predict_classifier(samp_cls, return_proba=True):
    """
    Hybrid predictor using GaussTree-Stack meta-classifier.

    Parameters
    ----------
    samp_cls : ndarray
        Preprocessed sample(s) for classification.

    return_proba : bool, optional
        If True, return class-membership probabilities.

    Returns
    -------
    Y_classifier : ndarray
        Predicted class labels from the stacking model.
    class_proba : ndarray (optional)
        Class-membership probabilities, only if return_proba is True.
    """
 
    # ---------- path ----------
    model_path = os.path.join("models", "hybrid_gnb_smote.joblib")

    # ---------- load model ----------
    model = joblib.load(model_path)

    # ---------- predict ----------
    Y_classifier = model.predict(samp_cls)
    class_proba = model.predict_proba(samp_cls) if return_proba else None

    return (Y_classifier, class_proba) if return_proba else Y_classifier



# ----- Functions for Dataset Operations & Model Training -----

def upload_dataset(text_widget):
    global df
    text_widget.delete('1.0', tk.END)
    
    df = load_dataset()
    text_widget.insert(tk.END, "Dataset loaded successfully.\n\n")
    text_widget.insert(tk.END,"Sample Dataset: " + str(df.head())+ "\n")

def process_dataset(text_widget):
    global df, X, y, label_encoders, eda
    text_widget.delete('1.0', tk.END)
    X,y,label_encoders= preprocess_data(df, is_train=True)
    text_widget.insert(tk.END, "Dataset Preprocessing and Normalizing is Completed\n")
    eda = perform_eda(X,y)

def Train_Test_Splitting(text_widget):
    global X, y, X_train, X_test, y_train, y_test
    text_widget.delete('1.0', tk.END)
    
    X_train, X_test, y_train, y_test= train_test_splitdata(X, y)

    text_widget.insert(tk.END, "Total records found in dataset: " + str(X.shape[0]) + "\n\n")
    text_widget.insert(tk.END, "Dataset Train and Test Split Completed" + "\n")
    text_widget.insert(tk.END, "Total records found in dataset to train: " + str(X_train.shape[0]) + "\n")
    text_widget.insert(tk.END, "Total records found in dataset to test: " + str(X_test.shape[0]) + "\n")    

def run_SVM(text_widget):
    global X_train, X_test, y_train, y_test
    text_widget.delete('1.0', tk.END)
    train_svm(X_train, y_train, X_test, y_test, text_widget)
    
def run_GNB(text_widget):
    global X_train, X_test, y_train, y_test
    text_widget.delete('1.0', tk.END)
    train_naive_bayes(X_train, y_train, X_test, y_test, text_widget)
    
def run_MNB(text_widget):
    global X_train, X_test, y_train, y_test
    text_widget.delete('1.0', tk.END)
    train_multinomial_nb(X_train, y_train, X_test, y_test, text_widget)
    

def run_hybrid(text_widget):
    global X_train, X_test, y_train, y_test
    text_widget.delete('1.0', tk.END)
    train_hybrid_gaussian_nb(X_train, y_train, X_test, y_test, text_widget)

def threat_prediction(text_widget):
    global test_data, label_encoders, df1,Y_classifier, class_mapping, predicted_labels, predictions_df
    text_widget.delete('1.0', tk.END)
    
    test_data = load_dataset()
    df1 = preprocess_data(test_data, is_train=False,label_encoders=None)
    Y_classifier, class_proba =  predict_classifier( df1, return_proba=True)
    class_mapping = {
        1: "Ramnit",
        2: "Lollipop",
        3: "Kelihos_ver3",
        4: "Vundo",
        5: "Simda",
        6: "Tracur",
        7: "Kelihos_ver1",
        8: "Obfuscator.ACY",
        9: "Gatak"
    }


    # Convert class numbers to names
    predicted_labels = [class_mapping.get(cls, "Unknown") for cls in Y_classifier]

    # Create a DataFrame with predictions
    predictions_df = test_data.copy()
    predictions_df["Predicted_Class"] = Y_classifier
    predictions_df["Predicted_Label"] = predicted_labels
    text_widget.insert(tk.END,str(predicted_labels)+"\n\n")


# ------------------ Admin & User Interfaces ------------------
def admin_interface():
    # Create a full-screen admin window
    admin_win = tk.Toplevel()
    admin_win.title("Admin Dashboard - Threat Classification System from Microsoft Data")
    sw, sh = admin_win.winfo_screenwidth(), admin_win.winfo_screenheight()
    admin_win.geometry(f"{sw}x{sh}")
    
    # Background
    bg_img = Image.open("background.png").resize((sw, sh), Image.LANCZOS)
    bg_photo = ImageTk.PhotoImage(bg_img)
    bg_label = tk.Label(admin_win, image=bg_photo)
    bg_label.image = bg_photo
    bg_label.place(x=0, y=0, relwidth=1, relheight=1)
    
    # A container for text area + button column
    content_frame = tk.Frame(admin_win, bg="black")
    content_frame.place(x=50, y=100, width=sw-100, height=sh-200)
    
    # — Left: large text box with its scrollbar
    text_area = tk.Text(content_frame, bg="black", fg="white", font=("Courier", 12))
    text_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scrollbar = tk.Scrollbar(content_frame, command=text_area.yview)
    scrollbar.pack(side=tk.LEFT, fill=tk.Y)
    text_area.configure(yscrollcommand=scrollbar.set)
    
    # — Right: vertical button stack
    btn_frame = tk.Frame(content_frame, bg="black", width=200)
    btn_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=20)
    
    btn_specs = [
        ("Upload Dataset",          lambda: upload_dataset(text_area)),
        ("Data Preprocessing",      lambda: process_dataset(text_area)),
        ("Data Splitting",          lambda: Train_Test_Splitting(text_area)),
        ("Train SVM Model",         lambda: run_SVM(text_area)),
        ("Train GNB Model",         lambda: run_GNB(text_area)),
        ("Train MNB Model",         lambda: run_MNB(text_area)),
        ("Hybrid GaussTree-Stack",  lambda: run_hybrid(text_area))
    ]
    
    # all buttons same size, stacked vertically
    for txt, cmd in btn_specs:
        btn = tk.Button(
            btn_frame, text=txt, command=cmd,
            width=20, height=2, font=("Arial", 12),
            bg="gray", fg="white"
        )
        btn.pack(pady=10)
    
    admin_win.mainloop()


def user_interface():
    user_win = tk.Toplevel()
    user_win.title("User Dashboard - Threat Prediction")
    sw, sh = user_win.winfo_screenwidth(), user_win.winfo_screenheight()
    user_win.geometry(f"{sw}x{sh}")

    # full-screen space background
    bg_img = Image.open("background.png").resize((sw, sh), Image.LANCZOS)
    bg_photo = ImageTk.PhotoImage(bg_img)
    tk.Label(user_win, image=bg_photo).place(x=0, y=0, relwidth=1, relheight=1)

    # — Text area + scrollbar (unchanged size)
    text_area = tk.Text(user_win, height=25, width=90,
                        bg="black", fg="white", font=("Courier", 12))
    text_area.place(x=50, y=100)
    scrollbar = tk.Scrollbar(user_win, command=text_area.yview)
    # place scrollbar immediately to the right of the text box
    scrollbar.place(x=50 + text_area.winfo_reqwidth(),
                    y=100,
                    height=text_area.winfo_reqheight())
    text_area.configure(yscrollcommand=scrollbar.set)

    # force geometry to settle so we can measure sizes
    user_win.update_idletasks()

    # — Single button, no extra frame
    btn = tk.Button(user_win, text="Threat Prediction on Test Data", command = lambda: threat_prediction(text_area),width=25, height=2,font=("Arial", 12),bg="gray", fg="white")
    # measure its pixel size
    btn_w = btn.winfo_reqwidth()
    btn_h = btn.winfo_reqheight()

    # compute x,y so it sits just right of the scrollbar and is vertically centered
    x = text_area.winfo_x() + text_area.winfo_width() + scrollbar.winfo_width() + 20
    y = text_area.winfo_y() + (text_area.winfo_height() // 2) - (btn_h // 2)

    btn.place(x=x, y=y)

    user_win.mainloop()


# ------------------ Login & Signup Windows ------------------
def admin_signup():
    signup_win = tk.Toplevel()
    signup_win.title("Admin Signup")
    signup_win.geometry("500x400")
    signup_win.configure(bg="#0d1b2a")
    
    tk.Label(signup_win, text="Admin Signup", font=("Arial", 20), bg="#0d1b2a", fg="white").pack(pady=20)
    tk.Label(signup_win, text="Username:", font=("Arial", 14), bg="#0d1b2a", fg="white").pack()
    username_entry = tk.Entry(signup_win, font=("Arial", 14))
    username_entry.pack(pady=10)
    tk.Label(signup_win, text="Password:", font=("Arial", 14), bg="#0d1b2a", fg="white").pack()
    password_entry = tk.Entry(signup_win, show="*", font=("Arial", 14))
    password_entry.pack(pady=10)
    
    def register_admin():
        username = username_entry.get()
        password = password_entry.get()
        if not username or not password:
            messagebox.showerror("Error", "Please fill all fields")
            return
        try:
            conn = sqlite3.connect(DB_NAME)
            c = conn.cursor()
            c.execute("INSERT INTO admins (username, password) VALUES (?, ?)", (username, password))
            conn.commit()
            conn.close()
            messagebox.showinfo("Success", "Admin registered successfully!")
            signup_win.destroy()
        except sqlite3.IntegrityError:
            messagebox.showerror("Error", "Username already exists!")
    
    tk.Button(signup_win, text="Sign Up", command=register_admin, font=("Arial", 14), bg="gray", fg="white").pack(pady=20)
    signup_win.mainloop()

def admin_login():
    login_win = tk.Toplevel()
    login_win.title("Admin Login")
    login_win.geometry("500x400")
    login_win.configure(bg="#0d1b2a")
    
    tk.Label(login_win, text="Admin Login", font=("Arial", 20), bg="#0d1b2a", fg="white").pack(pady=20)
    tk.Label(login_win, text="Username:", font=("Arial", 14), bg="#0d1b2a", fg="white").pack()
    username_entry = tk.Entry(login_win, font=("Arial", 14))
    username_entry.pack(pady=10)
    tk.Label(login_win, text="Password:", font=("Arial", 14), bg="#0d1b2a", fg="white").pack()
    password_entry = tk.Entry(login_win, show="*", font=("Arial", 14))
    password_entry.pack(pady=10)
            
    def check_admin():
        username = username_entry.get()
        password = password_entry.get()
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("SELECT * FROM admins WHERE username=? AND password=?", (username, password))
        result = c.fetchone()
        conn.close()
        if result:
            messagebox.showinfo("Success", "Admin Login Successful!")
            login_win.destroy()
            admin_interface()
        else:
            messagebox.showerror("Error", "Invalid Credentials")
    
    tk.Button(login_win, text="Login", command=check_admin, font=("Arial", 14), bg="gray", fg="white").pack(pady=20)
    login_win.mainloop()

def user_signup():
    signup_win = tk.Toplevel()
    signup_win.title("User Signup")
    signup_win.geometry("500x400")
    signup_win.configure(bg="#0d1b2a")
    
    tk.Label(signup_win, text="User Signup", font=("Arial", 20), bg="#0d1b2a", fg="white").pack(pady=20)
    tk.Label(signup_win, text="Username:", font=("Arial", 14), bg="#0d1b2a", fg="white").pack()
    username_entry = tk.Entry(signup_win, font=("Arial", 14))
    username_entry.pack(pady=10)
    tk.Label(signup_win, text="Password:", font=("Arial", 14), bg="#0d1b2a", fg="white").pack()
    password_entry = tk.Entry(signup_win, show="*", font=("Arial", 14))
    password_entry.pack(pady=10)
    
    def register_user():
        username = username_entry.get()
        password = password_entry.get()
        if not username or not password:
            messagebox.showerror("Error", "Please fill all fields")
            return
        try:
            conn = sqlite3.connect(DB_NAME)
            c = conn.cursor()
            c.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
            conn.commit()
            conn.close()
            messagebox.showinfo("Success", "User registered successfully!")
            signup_win.destroy()
        except sqlite3.IntegrityError:
            messagebox.showerror("Error", "Username already exists!")
    
    tk.Button(signup_win, text="Sign Up", command=register_user, font=("Arial", 14), bg="gray", fg="white").pack(pady=20)
    signup_win.mainloop()

def user_login():
    login_win = tk.Toplevel()
    login_win.title("User Login")
    login_win.geometry("500x400")
    login_win.configure(bg="#0d1b2a")
    
    tk.Label(login_win, text="User Login", font=("Arial", 20), bg="#0d1b2a", fg="white").pack(pady=20)
    tk.Label(login_win, text="Username:", font=("Arial", 14), bg="#0d1b2a", fg="white").pack()
    username_entry = tk.Entry(login_win, font=("Arial", 14))
    username_entry.pack(pady=10)
    tk.Label(login_win, text="Password:", font=("Arial", 14), bg="#0d1b2a", fg="white").pack()
    password_entry = tk.Entry(login_win, show="*", font=("Arial", 14))
    password_entry.pack(pady=10)
    
    def check_user():
        username = username_entry.get()
        password = password_entry.get()
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
        result = c.fetchone()
        conn.close()
        if result:
            messagebox.showinfo("Success", "User Login Successful!")
            login_win.destroy()
            user_interface()
        else:
            messagebox.showerror("Error", "Invalid Credentials")
    
    tk.Button(login_win, text="Login", command=check_user, font=("Arial", 14), bg="gray", fg="white").pack(pady=20)
    login_win.mainloop()

# ------------------ Main Login Window ------------------
def main_login():
    root = tk.Tk()
    root.title("Login - Threat Classification System")
    root.geometry("600x500")
    root.configure(bg="#0d1b2a")
    
    title = tk.Label(root, text="Welcome to the Threat Classification System", font=("Arial", 18, "bold"), bg="#0d1b2a", fg="white")
    title.pack(pady=30)
    
    btn_frame = tk.Frame(root, bg="#0d1b2a")
    btn_frame.pack(pady=20)
    
    # Admin options
    tk.Button(btn_frame, text="Admin Signup", command=admin_signup, width=15, height=2, font=("Arial", 12), bg="gray", fg="white").grid(row=0, column=0, padx=10, pady=10)
    tk.Button(btn_frame, text="Admin Login", command=admin_login, width=15, height=2, font=("Arial", 12), bg="gray", fg="white").grid(row=0, column=1, padx=10, pady=10)
    
    # User options
    tk.Button(btn_frame, text="User Signup", command=user_signup, width=15, height=2, font=("Arial", 12), bg="gray", fg="white").grid(row=1, column=0, padx=10, pady=10)
    tk.Button(btn_frame, text="User Login", command=user_login, width=15, height=2, font=("Arial", 12), bg="gray", fg="white").grid(row=1, column=1, padx=10, pady=10)
    
    root.mainloop()

# Start the application with the main login window
if __name__ == "__main__":
    main_login()
