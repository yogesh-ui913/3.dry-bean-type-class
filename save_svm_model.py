import pickle
import joblib
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
from scipy.stats import yeojohnson
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("TRAINING AND SAVING SVM MODEL")
print("=" * 60)

try:
    # 1. Load data
    print("\n[1/6] Loading data...")
    df_raw = pd.read_excel('dry Beans Multiclass Classification (1).xlsx')
    print(f"✓ Data loaded: {df_raw.shape}")
    
    # 2. Preprocessing: Yeo-Johnson & Cleaning
    print("\n[2/6] Preprocessing data...")
    numerical_features = df_raw.select_dtypes(include=np.number).columns.tolist()
    
    # Apply Yeo-Johnson transformation
    for feature in numerical_features:
        df_raw[feature], _ = yeojohnson(df_raw[feature])
    
    # IQR Outlier Removal
    df_c = df_raw.copy()
    for col in numerical_features:
        Q1, Q3 = df_c[col].quantile(0.25), df_c[col].quantile(0.75)
        IQR = Q3 - Q1
        df_c = df_c[(df_c[col] >= Q1 - 1.5 * IQR) & (df_c[col] <= Q3 + 1.5 * IQR)]
    
    df_c = df_c.drop(columns=['Solidity', 'ShapeFactor4'])
    print(f"✓ Data cleaned: {df_c.shape}")
    
    # 3. Scaling and Encoding
    print("\n[3/6] Scaling and encoding...")
    X_raw = df_c.drop('Class', axis=1)
    y_raw = df_c['Class']
    
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)
    print(f"✓ Classes: {le.classes_}")
    
    # 4. SMOTE & Split
    print("\n[4/6] Applying SMOTE and splitting data...")
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_scaled, y_encoded)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
    )
    print(f"✓ Train set: {X_train.shape}")
    print(f"✓ Test set: {X_test.shape}")
    
    # 5. Train SVM Model
    print("\n[5/6] Training SVM classifier...")
    svm_model = SVC(kernel='linear', random_state=42)
    svm_model.fit(X_train, y_train)
    
    # Evaluate
    train_score = svm_model.score(X_train, y_train)
    test_score = svm_model.score(X_test, y_test)
    print(f"✓ Model trained")
    print(f"  - Train Accuracy: {train_score:.4f}")
    print(f"  - Test Accuracy: {test_score:.4f}")
    
    # 6. Save in both formats
    print("\n[6/6] Saving models...")
    
    # Save as joblib
    joblib_filename = 'svm_bean_classifier.joblib'
    joblib.dump(svm_model, joblib_filename)
    print(f"✓ Joblib model saved: {joblib_filename}")
    
    # Save as pickle
    pkl_filename = 'svm_bean_classifier.pkl'
    with open(pkl_filename, 'wb') as file:
        pickle.dump(svm_model, file)
    print(f"✓ Pickle model saved: {pkl_filename}")
    
    print("\n" + "=" * 60)
    print("SVM MODEL SAVED SUCCESSFULLY!")
    print("=" * 60)
    print(f"\nFiles created:")
    print(f"  1. {joblib_filename}")
    print(f"  2. {pkl_filename}")
    print(f"\nYou can now use these models in your Streamlit app!")
    
except FileNotFoundError:
    print("\n❌ Error: 'dry Beans Multiclass Classification (1).xlsx' not found!")
    print("   Make sure the Excel file is in the same directory as this script.")
except Exception as e:
    print(f"\n❌ Error during training: {str(e)}")
    print("   Please check the error above and try again.")
