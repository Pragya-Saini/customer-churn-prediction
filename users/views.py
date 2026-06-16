from django.shortcuts import render, redirect
from django.contrib import messages
from django.conf import settings
from .forms import UserRegistrationForm
from .models import UserRegistrationModel
from django.http import HttpResponse

import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier



# =====================================================
# PATHS
# =====================================================
# =====================================================
# DATASET PATHS (BIGML ORANGE TELECOM)
# =====================================================
TRAIN_DATASET_PATH = os.path.join(
    settings.MEDIA_ROOT,
    'churn-bigml-80.csv'
)

TEST_DATASET_PATH = os.path.join(
    settings.MEDIA_ROOT,
    'churn-bigml-20.csv'
)

MODEL_PATH = os.path.join(
    settings.MEDIA_ROOT,
    'churn_eep_model.pkl'
)


# =====================================================
# GLOBALS
# =====================================================
global_model = None
preprocessor = None

# =====================================================
# PREPROCESS FOR TRAINING (ENCODING + SCALING ONLY)
# =====================================================
from sklearn.preprocessing import LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def prepare_data(train_path, test_path):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    target = 'Churn'
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]

    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    categorical_cols = X_train.select_dtypes(include='object').columns.tolist()
    numerical_cols = X_train.select_dtypes(exclude='object').columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ]
    )

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    return X_train, X_test, y_train, y_test, preprocessor

# =====================================================
# USER REGISTRATION
# =====================================================

def UserRegisterActions(request):
    print("➡️ UserRegisterActions called")

    if request.method == "POST":
        print("📥 POST data:", request.POST)

        form = UserRegistrationForm(request.POST)

        if form.is_valid():
            print("✅ Form valid")
            
            # Save the form without overriding 'status'
            user = form.save()  # status will automatically be 'waiting' from model default

            print("💾 User saved:", user.loginid, "Status:", user.status)
            messages.success(request, "Registration successful. Your status is waiting.")
            return redirect('UserRegisterActions')  # Redirect to the same page or login page

        else:
            print("❌ Form invalid")
            print("🧾 Errors:", form.errors)
            messages.error(request, "User already exists or invalid data. Please check the form.")

    else:
        print("📄 GET request")
    
    # For GET request or invalid form
    return render(request, 'UserRegistrations.html', {'form': UserRegistrationForm()})




# =====================================================
# USER LOGIN
# =====================================================


def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginname')
        pswd = request.POST.get('pswd')

        print("LOGIN ID ENTERED:", loginid)
        print("PASSWORD ENTERED:", pswd)

        try:
            user = UserRegistrationModel.objects.get(loginid=loginid)
            print("USER FOUND IN DATABASE")
            print("DB PASSWORD:", user.password)
            print("DB STATUS:", user.status)

            if user.password == pswd:
                print("PASSWORD MATCHED")

                if user.status == "activated":
                    print("ACCOUNT ACTIVATED - LOGIN SUCCESS")
                    request.session['loggeduser'] = user.name
                    return render(request, 'users/UserHome.html')
                else:
                    print("ACCOUNT NOT ACTIVATED")
                    messages.warning(request, 'Account not activated')
            else:
                print("PASSWORD NOT MATCHED")
                messages.error(request, 'Invalid credentials')

        except UserRegistrationModel.DoesNotExist:
            print("NO USER FOUND WITH THIS LOGIN ID")
            messages.error(request, 'Invalid credentials')

    return render(request, 'UserLogin.html')


def UserHome(request):
    return render(request, 'users/UserHome.html')

# =====================================================
# DATASET VIEW
# =====================================================
def DatasetView(request):
    df = pd.read_csv(TRAIN_DATASET_PATH)
    return render(request, 'users/viewdataset.html', {
        'data': df.to_html(classes='table table-striped')
    })

# =====================================================
# TRAINING (HIGH ACCURACY XGBOOST)
# =====================================================


MODEL_DIR = os.path.join(settings.MEDIA_ROOT,'models')

ANN_PATH = os.path.join(MODEL_DIR, 'ann_model.pkl')
RF_PATH  = os.path.join(MODEL_DIR, 'rf_model.pkl')
XGB_PATH = os.path.join(MODEL_DIR, 'xgb_model.pkl')
KNN_PATH = os.path.join(MODEL_DIR, 'knn_model.pkl')
EEP_PATH = os.path.join(MODEL_DIR, 'eep_model.pkl')


def training(request):
    try:
        # --------------------------------------------------
        # CREATE models/ DIRECTORY IF NOT EXISTS
        # --------------------------------------------------
        os.makedirs(MODEL_DIR, exist_ok=True)

        # --------------------------------------------------
        # LOAD DATA
        # --------------------------------------------------
        X_train, X_test, y_train, y_test, preprocessor = prepare_data(
            TRAIN_DATASET_PATH,
            TEST_DATASET_PATH
        )

        # ================= ANN =================
        ann = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=42
        )
        ann.fit(X_train, y_train)
        ann_pred = ann.predict(X_test)

        ann_acc = accuracy_score(y_test, ann_pred)
        ann_precision = precision_score(y_test, ann_pred)
        ann_recall = recall_score(y_test, ann_pred)
        ann_f1 = f1_score(y_test, ann_pred)

        joblib.dump(ann, ANN_PATH)

        # ================= RANDOM FOREST =================
        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            random_state=42
        )
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)

        rf_acc = accuracy_score(y_test, rf_pred)
        rf_precision = precision_score(y_test, rf_pred)
        rf_recall = recall_score(y_test, rf_pred)
        rf_f1 = f1_score(y_test, rf_pred)

        joblib.dump(rf, RF_PATH)

        # ================= XGBOOST =================
        xgb = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric='logloss',
            random_state=42
        )
        xgb.fit(X_train, y_train)
        xgb_pred = xgb.predict(X_test)

        xgb_acc = accuracy_score(y_test, xgb_pred)
        xgb_precision = precision_score(y_test, xgb_pred)
        xgb_recall = recall_score(y_test, xgb_pred)
        xgb_f1 = f1_score(y_test, xgb_pred)

        joblib.dump(xgb, XGB_PATH)

        # ================= KNN =================
        knn = KNeighborsClassifier(
            n_neighbors=7,
            weights='distance'
        )
        knn.fit(X_train, y_train)
        knn_pred = knn.predict(X_test)

        knn_acc = accuracy_score(y_test, knn_pred)
        knn_precision = precision_score(y_test, knn_pred)
        knn_recall = recall_score(y_test, knn_pred)
        knn_f1 = f1_score(y_test, knn_pred)

        joblib.dump(knn, KNN_PATH)

        # ================= ENSEMBLE (EEP) =================
        eep_model = VotingClassifier(
            estimators=[
                ('ann', ann),
                ('rf', rf),
                ('xgb', xgb),
                ('knn', knn)
            ],
            voting='soft',
            weights=[2, 3, 4, 1]
        )

        eep_model.fit(X_train, y_train)
        eep_pred = eep_model.predict(X_test)

        acc = accuracy_score(y_test, eep_pred)
        kappa = cohen_kappa_score(y_test, eep_pred)

        report = classification_report(y_test, eep_pred, output_dict=True)
        df_report = pd.DataFrame(report).transpose()

        joblib.dump(
            {'model': eep_model, 'preprocessor': preprocessor},
            EEP_PATH
        )

        print("✅ All models trained and saved successfully")

        return render(request, 'users/training.html', {
            'message': "✅ Training completed & models saved successfully",
            'acc': acc,
            'kappa': kappa,
            'nb': df_report.to_html(classes='table table-bordered'),

            'ann_acc': ann_acc,
            'rf_acc': rf_acc,
            'xgb_acc': xgb_acc,
            'knn_acc': knn_acc,
        })

    except Exception as e:
        return HttpResponse(f"❌ Training Error: {str(e)}")




# --------------------------------------------------
# MODEL PATH (media/models/)
# --------------------------------------------------
MODEL_PATH = os.path.join(
    settings.MEDIA_ROOT,
    'models',
    'eep_model.pkl'
)


# --------------------------------------------------
# MODEL PATH
# --------------------------------------------------
MODEL_PATH = os.path.join(
    settings.MEDIA_ROOT,
    'models',
    'eep_model.pkl'
)

def prediction(request):
    output = None

    if request.method == 'POST':
        try:
            print("📩 Prediction request received")

            # ---------------- LOAD MODEL ----------------
            saved = joblib.load(MODEL_PATH)
            model = saved['model']
            preprocessor = saved['preprocessor']

            form = request.POST  # ✅ THIS IS IMPORTANT

            # ---------------- SAFE READERS ----------------
            def s(name, default="No"):
                return form.get(name, default)

            def i(name, default=0):
                try:
                    return int(form.get(name))
                except:
                    return default

            def f(name, default=0.0):
                try:
                    return float(form.get(name))
                except:
                    return default

            # ---------------- INPUT DATA ----------------
            input_data = {
                'State': s('State'),
                'Account length': i('Account_length'),
                'Area code': i('Area_code'),
                'International plan': s('International_plan'),
                'Voice mail plan': s('Voice_mail_plan'),
                'Number vmail messages': i('Number_vmail_messages'),
                'Total day minutes': f('Total_day_minutes'),
                'Total day calls': i('Total_day_calls'),
                'Total day charge': f('Total_day_charge'),
                'Total eve minutes': f('Total_eve_minutes'),
                'Total eve calls': i('Total_eve_calls'),
                'Total eve charge': f('Total_eve_charge'),
                'Total night minutes': f('Total_night_minutes'),
                'Total night calls': i('Total_night_calls'),
                'Total night charge': f('Total_night_charge'),
                'Total intl minutes': f('Total_intl_minutes'),
                'Total intl calls': i('Total_intl_calls'),
                'Total intl charge': f('Total_intl_charge'),
                'Customer service calls': i('Customer_service_calls'),
            }

            df = pd.DataFrame([input_data])

            print("📊 Raw Input")
            print(df)

            # ---------------- ALIGN FEATURES ----------------
            expected_cols = list(preprocessor.feature_names_in_)
            df = df.reindex(columns=expected_cols, fill_value=0)

            # ---------------- PREDICTION ----------------
            X = preprocessor.transform(df)
            prob = model.predict_proba(X)[0][1]
            churn = "Yes" if prob >= 0.5 else "No"

            output = {
                'result': churn,
                'probability': round(prob * 100, 2)
            }

            print("🎯 RESULT:", output)

        except Exception as e:
            print("❌ Prediction Error:", str(e))
            output = {'error': str(e)}

    return render(request, 'users/predictForm1.html', {
        'output': output
    })