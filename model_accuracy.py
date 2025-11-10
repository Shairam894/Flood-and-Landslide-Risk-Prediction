import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from preprocessing import DataPreprocessor

def evaluate_models():
    """Comprehensive model evaluation with accuracy metrics"""
    
    print("Starting Model Accuracy Evaluation...")
    print("=" * 60)
    
    # Initialize preprocessor and create dataset
    preprocessor = DataPreprocessor()
    df = preprocessor.create_synthetic_dataset(2000)  # Larger dataset for better evaluation
    
    print(f"Dataset created with {len(df)} samples")
    print(f"Flood Risk distribution: {df['Flood_Risk'].value_counts().to_dict()}")
    print(f"Landslide Risk distribution: {df['Landslide_Risk'].value_counts().to_dict()}")
    print("-" * 60)
    
    # Preprocess data
    X_flood_res, y_flood_res, X_land_res, y_land_res, X_scaled = preprocessor.preprocess_training_data(df)
    
    # Split data for testing
    X_flood_train, X_flood_test, y_flood_train, y_flood_test = train_test_split(
        X_flood_res, y_flood_res, test_size=0.2, random_state=42, stratify=y_flood_res
    )
    
    X_land_train, X_land_test, y_land_train, y_land_test = train_test_split(
        X_land_res, y_land_res, test_size=0.2, random_state=42, stratify=y_land_res
    )
    
    # Define models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'SVM': SVC(probability=True, random_state=42)
    }
    
    # Evaluate Flood Risk Models
    print("FLOOD RISK MODEL EVALUATION")
    print("=" * 60)
    
    flood_results = {}
    for name, model in models.items():
        print(f"\nEvaluating {name} for Flood Risk...")
        
        # Train model
        model.fit(X_flood_train, y_flood_train)
        
        # Predictions
        y_pred = model.predict(X_flood_test)
        y_pred_proba = model.predict_proba(X_flood_test)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y_flood_test, y_pred)
        auc_score = roc_auc_score(y_flood_test, y_pred_proba)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_flood_train, y_flood_train, cv=5)
        
        flood_results[name] = {
            'accuracy': accuracy,
            'auc_score': auc_score,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_pred,
            'actual': y_flood_test
        }
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC Score: {auc_score:.4f}")
        print(f"Cross-validation: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Classification report
        print(f"\nClassification Report for {name}:")
        print(classification_report(y_flood_test, y_pred))
    
    # Evaluate Landslide Risk Models
    print("\nLANDSLIDE RISK MODEL EVALUATION")
    print("=" * 60)
    
    landslide_results = {}
    for name, model in models.items():
        print(f"\nEvaluating {name} for Landslide Risk...")
        
        # Train model
        model.fit(X_land_train, y_land_train)
        
        # Predictions
        y_pred = model.predict(X_land_test)
        y_pred_proba = model.predict_proba(X_land_test)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y_land_test, y_pred)
        auc_score = roc_auc_score(y_land_test, y_pred_proba)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_land_train, y_land_train, cv=5)
        
        landslide_results[name] = {
            'accuracy': accuracy,
            'auc_score': auc_score,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_pred,
            'actual': y_land_test
        }
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC Score: {auc_score:.4f}")
        print(f"Cross-validation: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Classification report
        print(f"\nClassification Report for {name}:")
        print(classification_report(y_land_test, y_pred))
    
    # Summary Results
    print("\nMODEL PERFORMANCE SUMMARY")
    print("=" * 60)
    
    print("\nFLOOD RISK MODELS:")
    print("-" * 40)
    for name, results in flood_results.items():
        print(f"{name:20} | Accuracy: {results['accuracy']:.4f} | AUC: {results['auc_score']:.4f} | CV: {results['cv_mean']:.4f}")
    
    print("\nLANDSLIDE RISK MODELS:")
    print("-" * 40)
    for name, results in landslide_results.items():
        print(f"{name:20} | Accuracy: {results['accuracy']:.4f} | AUC: {results['auc_score']:.4f} | CV: {results['cv_mean']:.4f}")
    
    # Best models
    best_flood = max(flood_results.items(), key=lambda x: x[1]['accuracy'])
    best_landslide = max(landslide_results.items(), key=lambda x: x[1]['accuracy'])
    
    print(f"\nBEST MODELS:")
    print(f"Flood Risk: {best_flood[0]} (Accuracy: {best_flood[1]['accuracy']:.4f})")
    print(f"Landslide Risk: {best_landslide[0]} (Accuracy: {best_landslide[1]['accuracy']:.4f})")
    
    # Save results to file
    save_results_to_file(flood_results, landslide_results, best_flood, best_landslide)
    
    return flood_results, landslide_results

def save_results_to_file(flood_results, landslide_results, best_flood, best_landslide):
    """Save detailed results to a text file"""
    
    with open('model_accuracy_report.txt', 'w') as f:
        f.write("FLOOD & LANDSLIDE RISK PREDICTION - MODEL ACCURACY REPORT\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("FLOOD RISK MODEL RESULTS:\n")
        f.write("-" * 50 + "\n")
        for name, results in flood_results.items():
            f.write(f"\n{name}:\n")
            f.write(f"  Accuracy: {results['accuracy']:.4f}\n")
            f.write(f"  AUC Score: {results['auc_score']:.4f}\n")
            f.write(f"  Cross-validation: {results['cv_mean']:.4f} (+/- {results['cv_std'] * 2:.4f})\n")
        
        f.write(f"\nLANDSLIDE RISK MODEL RESULTS:\n")
        f.write("-" * 50 + "\n")
        for name, results in landslide_results.items():
            f.write(f"\n{name}:\n")
            f.write(f"  Accuracy: {results['accuracy']:.4f}\n")
            f.write(f"  AUC Score: {results['auc_score']:.4f}\n")
            f.write(f"  Cross-validation: {results['cv_mean']:.4f} (+/- {results['cv_std'] * 2:.4f})\n")
        
        f.write(f"\nBEST PERFORMING MODELS:\n")
        f.write("-" * 50 + "\n")
        f.write(f"Flood Risk: {best_flood[0]} (Accuracy: {best_flood[1]['accuracy']:.4f})\n")
        f.write(f"Landslide Risk: {best_landslide[0]} (Accuracy: {best_landslide[1]['accuracy']:.4f})\n")
        
        f.write(f"\nMODEL COMPARISON:\n")
        f.write("-" * 50 + "\n")
        f.write("Model                | Flood Acc | Landslide Acc | Avg Acc\n")
        f.write("-" * 50 + "\n")
        
        for name in flood_results.keys():
            flood_acc = flood_results[name]['accuracy']
            land_acc = landslide_results[name]['accuracy']
            avg_acc = (flood_acc + land_acc) / 2
            f.write(f"{name:20} | {flood_acc:.4f}    | {land_acc:.4f}       | {avg_acc:.4f}\n")
    
    print(f"\nDetailed results saved to 'model_accuracy_report.txt'")

def quick_accuracy_check():
    """Quick accuracy check for existing models"""
    print("Quick Model Accuracy Check")
    print("=" * 40)
    
    try:
        from sklearn.metrics import accuracy_score
        import joblib
        
        # This would work if models are already trained and saved
        print("Checking for existing trained models...")
        
        models_exist = True
        try:
            flood_rf = joblib.load("flood_RandomForest.pkl")
            landslide_lr = joblib.load("landslide_LogisticRegression.pkl")
        except FileNotFoundError:
            models_exist = False
        
        if models_exist:
            print("Found existing models")
            print("Flood Model: Random Forest")
            print("Landslide Model: Logistic Regression")
        else:
            print("No existing models found. Run train_model.py first.")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    print("Choose evaluation type:")
    print("1. Full Model Evaluation (Recommended)")
    print("2. Quick Accuracy Check")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == "1":
        flood_results, landslide_results = evaluate_models()
    elif choice == "2":
        quick_accuracy_check()
    else:
        print("Invalid choice. Running full evaluation...")
        flood_results, landslide_results = evaluate_models()
    
    print("\nEvaluation completed!")