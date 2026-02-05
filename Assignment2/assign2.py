"""
Federated Learning Data Preprocessing and Partitioning
Student Performance Dataset
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# ============================================================================
# STEP 1: GENERATE REALISTIC STUDENT PERFORMANCE DATASET
# ============================================================================

def generate_student_dataset(n_students=1000):
    """
    Generate a realistic student performance dataset
    """
    print("=" * 70)
    print("STEP 1: GENERATING STUDENT PERFORMANCE DATASET")
    print("=" * 70)
    
    # Student IDs
    student_ids = [f"STU{str(i).zfill(4)}" for i in range(1, n_students + 1)]
    
    # Study hours per week (0-40 hours, with some correlation to performance)
    study_hours = np.random.gamma(shape=3, scale=3, size=n_students)
    study_hours = np.clip(study_hours, 0, 40)
    
    # Attendance percentage (40-100%)
    attendance = np.random.beta(a=8, b=2, size=n_students) * 60 + 40
    attendance = np.clip(attendance, 0, 100)
    
    # Previous GPA (0-4.0)
    previous_gpa = np.random.beta(a=5, b=2, size=n_students) * 4
    
    # Internal marks (0-100)
    internal_marks = (
        0.3 * study_hours * 2 +
        0.3 * attendance * 0.6 +
        0.2 * previous_gpa * 15 +
        np.random.normal(0, 8, n_students)
    )
    internal_marks = np.clip(internal_marks, 0, 100)
    
    # Assignment scores (0-100)
    assignment_scores = (
        0.4 * study_hours * 2 +
        0.2 * attendance * 0.5 +
        0.3 * previous_gpa * 15 +
        np.random.normal(0, 10, n_students)
    )
    assignment_scores = np.clip(assignment_scores, 0, 100)
    
    # Class participation (0-100)
    class_participation = (
        0.5 * attendance * 0.8 +
        0.3 * study_hours * 1.5 +
        np.random.normal(0, 12, n_students)
    )
    class_participation = np.clip(class_participation, 0, 100)
    
    # Final score (0-100) - target variable
    final_score = (
        0.25 * study_hours * 2 +
        0.25 * attendance * 0.7 +
        0.20 * internal_marks +
        0.15 * assignment_scores +
        0.10 * class_participation +
        0.05 * previous_gpa * 15 +
        np.random.normal(0, 5, n_students)
    )
    final_score = np.clip(final_score, 0, 100)
    
    # Gender (for diversity)
    gender = np.random.choice(['Male', 'Female', 'Other'], size=n_students, p=[0.48, 0.48, 0.04])
    
    # Department
    departments = np.random.choice(
        ['Computer Science', 'Mathematics', 'Physics', 'Chemistry', 'Biology'],
        size=n_students,
        p=[0.3, 0.2, 0.2, 0.15, 0.15]
    )
    
    # Create DataFrame
    df = pd.DataFrame({
        'student_id': student_ids,
        'study_hours': study_hours,
        'attendance': attendance,
        'previous_gpa': previous_gpa,
        'internal_marks': internal_marks,
        'assignment_scores': assignment_scores,
        'class_participation': class_participation,
        'gender': gender,
        'department': departments,
        'final_score': final_score
    })
    
    # Introduce missing values randomly (5-10% missing)
    missing_columns = ['study_hours', 'attendance', 'internal_marks', 'assignment_scores', 'class_participation']
    for col in missing_columns:
        missing_indices = np.random.choice(df.index, size=int(0.05 * len(df)), replace=False)
        df.loc[missing_indices, col] = np.nan
    
    print(f"\n✓ Generated dataset with {n_students} students")
    print(f"✓ Features: {list(df.columns)}")
    print(f"\nDataset Info:")
    print(df.info())
    print(f"\nFirst few rows:")
    print(df.head(10))
    
    return df


# ============================================================================
# STEP 2: DATA CLEANING
# ============================================================================

def clean_data(df):
    """
    Clean the dataset by handling missing values and outliers
    """
    print("\n" + "=" * 70)
    print("STEP 2: DATA CLEANING")
    print("=" * 70)
    
    df_clean = df.copy()
    
    # Check for missing values
    print("\nMissing values before cleaning:")
    missing_before = df_clean.isnull().sum()
    print(missing_before[missing_before > 0])
    
    # Strategy 1: Fill numerical missing values with median (robust to outliers)
    numerical_cols = ['study_hours', 'attendance', 'previous_gpa', 'internal_marks', 
                      'assignment_scores', 'class_participation', 'final_score']
    
    for col in numerical_cols:
        if df_clean[col].isnull().sum() > 0:
            median_value = df_clean[col].median()
            df_clean[col].fillna(median_value, inplace=True)
            print(f"✓ Filled {col} missing values with median: {median_value:.2f}")
    
    # Strategy 2: Fill categorical missing values with mode
    categorical_cols = ['gender', 'department']
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0:
            mode_value = df_clean[col].mode()[0]
            df_clean[col].fillna(mode_value, inplace=True)
            print(f"✓ Filled {col} missing values with mode: {mode_value}")
    
    # Check for missing values after cleaning
    print("\nMissing values after cleaning:")
    missing_after = df_clean.isnull().sum()
    print(missing_after[missing_after > 0] if missing_after.sum() > 0 else "No missing values!")
    
    # Remove duplicates if any
    duplicates = df_clean.duplicated().sum()
    if duplicates > 0:
        df_clean.drop_duplicates(inplace=True)
        print(f"\n✓ Removed {duplicates} duplicate rows")
    else:
        print("\n✓ No duplicate rows found")
    
    print(f"\n✓ Clean dataset shape: {df_clean.shape}")
    
    return df_clean


# ============================================================================
# STEP 3: DATA NORMALIZATION
# ============================================================================

def normalize_data(df, method='standard'):
    """
    Normalize numerical features
    method: 'standard' (z-score) or 'minmax' (0-1 scaling)
    """
    print("\n" + "=" * 70)
    print(f"STEP 3: DATA NORMALIZATION (Method: {method.upper()})")
    print("=" * 70)
    
    df_normalized = df.copy()
    
    # Select numerical columns to normalize (excluding student_id and target)
    numerical_cols = ['study_hours', 'attendance', 'previous_gpa', 'internal_marks', 
                      'assignment_scores', 'class_participation']
    
    # Store original statistics
    print("\nOriginal data statistics:")
    print(df[numerical_cols].describe())
    
    if method == 'standard':
        scaler = StandardScaler()
        print("\n✓ Using StandardScaler (mean=0, std=1)")
    elif method == 'minmax':
        scaler = MinMaxScaler()
        print("\n✓ Using MinMaxScaler (range=[0,1])")
    else:
        raise ValueError("Method must be 'standard' or 'minmax'")
    
    # Fit and transform
    df_normalized[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    
    print("\nNormalized data statistics:")
    print(df_normalized[numerical_cols].describe())
    
    # One-hot encode categorical variables
    df_normalized = pd.get_dummies(df_normalized, columns=['gender', 'department'], drop_first=True)
    
    print(f"\n✓ Data normalized successfully")
    print(f"✓ Shape after encoding: {df_normalized.shape}")
    
    return df_normalized, scaler


# ============================================================================
# STEP 4: FEDERATED LEARNING PARTITIONING
# ============================================================================

def partition_data_iid(df, num_clients=5, test_size=0.2):
    """
    Partition data into IID (Independent and Identically Distributed) manner
    Each client gets random samples from the entire dataset
    """
    print("\n" + "=" * 70)
    print(f"STEP 4: FEDERATED PARTITIONING - IID METHOD")
    print("=" * 70)
    print(f"Number of clients: {num_clients}")
    
    # Separate features and target
    X = df.drop(['student_id', 'final_score'], axis=1, errors='ignore')
    y = df['final_score']
    
    # Shuffle the data
    indices = np.random.permutation(len(df))
    X = X.iloc[indices].reset_index(drop=True)
    y = y.iloc[indices].reset_index(drop=True)
    
    # Split into train and test (global test set)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    print(f"\n✓ Global train set: {len(X_train)} samples")
    print(f"✓ Global test set: {len(X_test)} samples")
    
    # Partition training data among clients
    samples_per_client = len(X_train) // num_clients
    client_data = {}
    
    for i in range(num_clients):
        start_idx = i * samples_per_client
        end_idx = start_idx + samples_per_client if i < num_clients - 1 else len(X_train)
        
        client_X = X_train.iloc[start_idx:end_idx]
        client_y = y_train.iloc[start_idx:end_idx]
        
        client_data[f'client_{i+1}'] = {
            'X_train': client_X,
            'y_train': client_y,
            'num_samples': len(client_X)
        }
        
        print(f"\n✓ Client {i+1}: {len(client_X)} samples")
        print(f"  - Features shape: {client_X.shape}")
        print(f"  - Target mean: {client_y.mean():.2f}, std: {client_y.std():.2f}")
    
    # Global test set (shared for evaluation)
    client_data['global_test'] = {
        'X_test': X_test,
        'y_test': y_test
    }
    
    return client_data


def partition_data_non_iid(df, num_clients=5, test_size=0.2, skew_factor=2):
    """
    Partition data into Non-IID manner
    Each client gets data skewed towards certain departments or performance ranges
    """
    print("\n" + "=" * 70)
    print(f"STEP 4: FEDERATED PARTITIONING - NON-IID METHOD")
    print("=" * 70)
    print(f"Number of clients: {num_clients}")
    print(f"Skew factor: {skew_factor}")
    
    # Create a copy to work with
    df_copy = df.copy()
    
    # Separate features and target
    X = df_copy.drop(['student_id', 'final_score'], axis=1, errors='ignore')
    y = df_copy['final_score']
    
    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    print(f"\n✓ Global train set: {len(X_train)} samples")
    print(f"✓ Global test set: {len(X_test)} samples")
    
    # Create performance-based partitions (Non-IID)
    # Combine X_train and y_train temporarily
    train_combined = X_train.copy()
    train_combined['final_score'] = y_train.values
    
    # Sort by final score to create skewed distributions
    train_combined = train_combined.sort_values('final_score').reset_index(drop=True)
    
    client_data = {}
    samples_per_client = len(train_combined) // num_clients
    
    for i in range(num_clients):
        # Create overlapping windows with skew
        center = (i * len(train_combined)) // num_clients + len(train_combined) // (2 * num_clients)
        start_idx = max(0, center - samples_per_client // 2)
        end_idx = min(len(train_combined), center + samples_per_client // 2)
        
        client_df = train_combined.iloc[start_idx:end_idx]
        
        # Shuffle within client to add some randomness
        client_df = client_df.sample(frac=1, random_state=42+i).reset_index(drop=True)
        
        client_X = client_df.drop('final_score', axis=1)
        client_y = client_df['final_score']
        
        client_data[f'client_{i+1}'] = {
            'X_train': client_X,
            'y_train': client_y,
            'num_samples': len(client_X)
        }
        
        print(f"\n✓ Client {i+1}: {len(client_X)} samples")
        print(f"  - Features shape: {client_X.shape}")
        print(f"  - Target range: [{client_y.min():.2f}, {client_y.max():.2f}]")
        print(f"  - Target mean: {client_y.mean():.2f}, std: {client_y.std():.2f}")
    
    # Global test set
    client_data['global_test'] = {
        'X_test': X_test,
        'y_test': y_test
    }
    
    return client_data


# ============================================================================
# STEP 5: SAVE PARTITIONED DATA
# ============================================================================

def save_partitioned_data(client_data, output_dir='outputs', prefix=''):
    """
    Save partitioned data to CSV files
    """
    print("\n" + "=" * 70)
    print("STEP 5: SAVING PARTITIONED DATA")
    print("=" * 70)
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    saved_files = []
    
    for client_name, data in client_data.items():
        if client_name == 'global_test':
            # Save global test set
            test_df = pd.DataFrame(data['X_test'])
            test_df['final_score'] = data['y_test'].values
            filename = f"{output_dir}/{prefix}global_test_set.csv"
            test_df.to_csv(filename, index=False)
            saved_files.append(filename)
            print(f"\n✓ Saved global test set: {filename}")
            print(f"  - Shape: {test_df.shape}")
        else:
            # Save client data
            client_df = pd.DataFrame(data['X_train'])
            client_df['final_score'] = data['y_train'].values
            filename = f"{output_dir}/{prefix}{client_name}_data.csv"
            client_df.to_csv(filename, index=False)
            saved_files.append(filename)
            print(f"\n✓ Saved {client_name}: {filename}")
            print(f"  - Shape: {client_df.shape}")
    
    return saved_files


# ============================================================================
# STEP 6: VISUALIZATION
# ============================================================================

def visualize_data_distribution(client_data, output_dir='outputs', prefix=''):
    """
    Create visualizations of data distribution across clients
    """
    print("\n" + "=" * 70)
    print("STEP 6: CREATING VISUALIZATIONS")
    print("=" * 70)
    
    # Prepare data for visualization
    client_names = []
    sample_counts = []
    mean_scores = []
    std_scores = []
    
    for client_name, data in client_data.items():
        if client_name != 'global_test':
            client_names.append(client_name.replace('_', ' ').title())
            sample_counts.append(data['num_samples'])
            mean_scores.append(data['y_train'].mean())
            std_scores.append(data['y_train'].std())
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Federated Learning - Data Distribution Analysis', fontsize=16, fontweight='bold')
    
    # 1. Sample distribution
    axes[0, 0].bar(client_names, sample_counts, color='skyblue', edgecolor='navy', alpha=0.7)
    axes[0, 0].set_xlabel('Clients', fontweight='bold')
    axes[0, 0].set_ylabel('Number of Samples', fontweight='bold')
    axes[0, 0].set_title('Sample Distribution Across Clients')
    axes[0, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(sample_counts):
        axes[0, 0].text(i, v + 5, str(v), ha='center', va='bottom', fontweight='bold')
    
    # 2. Mean scores
    axes[0, 1].bar(client_names, mean_scores, color='lightcoral', edgecolor='darkred', alpha=0.7)
    axes[0, 1].set_xlabel('Clients', fontweight='bold')
    axes[0, 1].set_ylabel('Mean Final Score', fontweight='bold')
    axes[0, 1].set_title('Average Performance Across Clients')
    axes[0, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(mean_scores):
        axes[0, 1].text(i, v + 1, f'{v:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # 3. Score distribution (box plot)
    score_data = [data['y_train'].values for client_name, data in client_data.items() 
                  if client_name != 'global_test']
    bp = axes[1, 0].boxplot(score_data, labels=client_names, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightgreen')
        patch.set_alpha(0.7)
    axes[1, 0].set_xlabel('Clients', fontweight='bold')
    axes[1, 0].set_ylabel('Final Score Distribution', fontweight='bold')
    axes[1, 0].set_title('Score Distribution Across Clients (Box Plot)')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # 4. Standard deviation
    axes[1, 1].bar(client_names, std_scores, color='plum', edgecolor='purple', alpha=0.7)
    axes[1, 1].set_xlabel('Clients', fontweight='bold')
    axes[1, 1].set_ylabel('Standard Deviation', fontweight='bold')
    axes[1, 1].set_title('Score Variability Across Clients')
    axes[1, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(std_scores):
        axes[1, 1].text(i, v + 0.3, f'{v:.1f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    viz_filename = f"{output_dir}/{prefix}data_distribution_visualization.png"
    plt.savefig(viz_filename, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved visualization: {viz_filename}")
    
    return viz_filename


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution function
    """
    print("\n" + "=" * 70)
    print("FEDERATED LEARNING: DATA PREPROCESSING & PARTITIONING")
    print("Student Performance Dataset")
    print("=" * 70)
    
    # Configuration
    NUM_STUDENTS = 1000
    NUM_CLIENTS = 5
    TEST_SIZE = 0.2
    NORMALIZATION_METHOD = 'standard'  # 'standard' or 'minmax'
    PARTITION_METHOD = 'iid'  # 'iid' or 'non-iid'
    
    # Step 1: Generate dataset
    df = generate_student_dataset(n_students=NUM_STUDENTS)
    
    # Save original dataset
    os.makedirs('outputs', exist_ok=True)
    df.to_csv('outputs/original_student_dataset.csv', index=False)
    print(f"\n✓ Saved original dataset: outputs/original_student_dataset.csv")
    
    # Step 2: Clean data
    df_clean = clean_data(df)
    df_clean.to_csv('outputs/cleaned_student_dataset.csv', index=False)
    print(f"\n✓ Saved cleaned dataset: outputs/cleaned_student_dataset.csv")
    
    # Step 3: Normalize data
    df_normalized, scaler = normalize_data(df_clean, method=NORMALIZATION_METHOD)
    df_normalized.to_csv('outputs/normalized_student_dataset.csv', index=False)
    print(f"\n✓ Saved normalized dataset: outputs/normalized_student_dataset.csv")
    
    # Step 4: Partition data for federated learning
    if PARTITION_METHOD == 'iid':
        client_data = partition_data_iid(df_normalized, num_clients=NUM_CLIENTS, test_size=TEST_SIZE)
        prefix = 'iid_'
    else:
        client_data = partition_data_non_iid(df_normalized, num_clients=NUM_CLIENTS, test_size=TEST_SIZE)
        prefix = 'non_iid_'
    
    # Step 5: Save partitioned data
    saved_files = save_partitioned_data(client_data, prefix=prefix)
    
    # Step 6: Create visualizations
    viz_file = visualize_data_distribution(client_data, prefix=prefix)
    
    # Summary Report
    print("\n" + "=" * 70)
    print("PROCESSING COMPLETE - SUMMARY")
    print("=" * 70)
    print(f"\n✓ Total students: {NUM_STUDENTS}")
    print(f"✓ Number of federated clients: {NUM_CLIENTS}")
    print(f"✓ Partition method: {PARTITION_METHOD.upper()}")
    print(f"✓ Normalization method: {NORMALIZATION_METHOD.upper()}")
    print(f"✓ Test set size: {TEST_SIZE * 100}%")
    
    print("\n📊 Data Distribution:")
    for client_name, data in client_data.items():
        if client_name != 'global_test':
            print(f"  • {client_name}: {data['num_samples']} samples")
    
    print(f"\n📁 All files saved to: outputs/")
    print("\n" + "=" * 70)
    print("✅ FEDERATED LEARNING PREPROCESSING COMPLETE!")
    print("=" * 70)
    
    return saved_files + [viz_file]


if __name__ == "__main__":
    files = main()