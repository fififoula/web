from flask import Flask, render_template, request, redirect, url_for, flash,session

import pandas as pd

import numpy as np

from sklearn.neural_network import MLPRegressor

from sklearn.preprocessing import StandardScaler

from sklearn.impute import SimpleImputer

import warnings

import mysql.connector

from werkzeug.security import generate_password_hash

from werkzeug.security import check_password_hash

warnings.filterwarnings("ignore")

from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS # للسماح لصفحة الويب بالوصول للبيانات
import json
import logging

# ---------------- LOAD DATA ----------------

soil_df = pd.read_csv("Soil_Database.csv")

crops_df = pd.read_csv("Crop_Requirements.csv")



# تجهيز بيانات المحاصيل

crops_df['crop_name_en'] = crops_df['crop'].apply(lambda x: x.split('(')[0].strip())

soil_features = ['ph', 'salinity', 'organic_matter']

target = 'suitability_score'



# تجهيز بيانات التربة

X = soil_df[soil_features].copy()

y = soil_df[target].copy()



imputer = SimpleImputer(strategy='mean')

X_imputed = imputer.fit_transform(X)

X_imputed_df = pd.DataFrame(X_imputed, columns=soil_features)



scalerr = StandardScaler()

X_scaled = scalerr.fit_transform(X_imputed_df)



mlp_modell = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42,

                         solver='adam', early_stopping=True)

mlp_modell.fit(X_scaled, y)



# -------- دالة تقييم ملائمة المحاصيل ----------

def calculate_crop_suitability(soil_params, crop_row):

    scores = {}

    params_to_check = {

        'ph': ('min_ph', 'max_ph'),

        'ec': ('min_ec', 'max_ec'),

        'om': ('min_om', 'max_om'),

        'n': ('min_n', 'max_n'),

        'p': ('min_p', 'max_p'),

        'k': ('min_k', 'max_k')

    }



    current_soil_params = soil_params.copy()

    current_soil_params['ec'] = current_soil_params.pop('salinity')



    for soil_key, (min_col, max_col) in params_to_check.items():

        soil_value = current_soil_params[soil_key]

        min_req = crop_row[min_col]

        max_req = crop_row[max_col]

        range_size = max_req - min_req if (max_req - min_req) > 0 else 1.0



        if min_req <= soil_value <= max_req:

            score = 1.0

        else:

            distance = min_req - soil_value if soil_value < min_req else soil_value - max_req

            normalized_distance = distance / range_size

            score = np.exp(-1.5 * normalized_distance)

        scores[soil_key] = score



    final_suitability = np.power(np.prod(list(scores.values())), 1/len(scores)) * 100

    return final_suitability



# ---------------- FLASK APP ----------------

app = Flask(__name__)
app.secret_key = "my_super_secret_key_123456789" 


# الصفحة الرئيسية

@app.route('/')

def index():

    return render_template("index.html")



# صفحة رفع بيانات التربة

@app.route('/testsol', methods=['GET', 'POST'])

def testsol():

    if request.method == 'POST':

        wilaya = request.form['wilaya']



        # جلب البيانات من النموذج

        params = {

            'ph': float(request.form['ph']),

            'salinity': float(request.form['salinity']),

            'om': float(request.form['om']),

            'n': float(request.form['n']),

            'p': float(request.form['p']),

            'k': float(request.form['k'])

        }



        # --- توقع درجة التربة ---

        input_ml = pd.DataFrame([{

            'ph': params['ph'],

            'salinity': params['salinity'],

            'organic_matter': params['om']

        }])

        input_scaled = scalerr.transform(input_ml[soil_features])

        predicted_score = mlp_modell.predict(input_scaled)[0]

        predicted_score = float(np.clip(predicted_score, 0, 100))

        params['predicted_score'] = predicted_score



        # --- حساب ملائمة المحاصيل ---

        crop_results = []

        for _, c in crops_df.iterrows():

            score = calculate_crop_suitability(params.copy(), c)

            crop_results.append((c['crop_name_en'], score))



        crop_results = sorted(crop_results, key=lambda x: x[1], reverse=True)[:3]



        return render_template("resultasol.html",

                               wilaya=wilaya,

                               predicted_score=predicted_score,

                               crops=crop_results)



    return render_template('testsol.html')



# تعديل /resultasol لقبول GET و POST لتجنب Not Found

@app.route('/resultasol', methods=['GET', 'POST'])

def resultasol():

    # إذا دخل المستخدم مباشرة عبر المتصفح GET

    return render_template("resultasol.html",

                           wilaya=None,

                           predicted_score=None,

                           crops=[])                  











FILE_NAME = "irrigation_water_database_500.csv"

water_df = pd.read_csv(FILE_NAME)



ml_features = ['EC_dS_per_m', 'pH', 'SAR', 'Cl_mg_per_L', 'NO3_mg_per_L']

target = 'suitability_score'



suitability_mapping = {

    'Excellent': 95,

    'Medium': 70,

    'Not suitable': 40,

    'Poor': 50

}

water_df[target] = water_df['final_suitability'].map(suitability_mapping).fillna(50)



X = water_df[ml_features]

y = water_df[target]



imputer = SimpleImputer(strategy="mean")

X_imputed = imputer.fit_transform(X)



scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_imputed)



mlp_model = MLPRegressor(

    hidden_layer_sizes=(100, 50),

    max_iter=500,

    random_state=42,

    early_stopping=True

)

mlp_model.fit(X_scaled, y)



# -------------------------------------------------------------------

# CLASSIFICATION FUNCTION

# -------------------------------------------------------------------

def classify_water_suitability(user_params, predicted_score):



    if predicted_score >= 90:

        status_text = "Excellent"

        status_emoji = "✅"

    elif predicted_score >= 70:

        status_text = "Moderate"

        status_emoji = "⚠️"

    else:

        status_text = "Unsuitable"

        status_emoji = "❌"



    microbe_level = user_params['e_coli']

    if microbe_level > 100:

        safety_status = "Unsafe: Requires Mandatory Disinfection."

    elif microbe_level > 10:

        safety_status = "Risky: Needs Disinfection."

    else:

        safety_status = "Safe: Can be used directly."



    advice_lines = []



    if "Disinfection" in safety_status:

        advice_lines.append(

            f"🚨 E. coli count ({microbe_level:.0f} CFU) is high. Use chlorination or UV."

        )



    if user_params['ec'] > 3:

        advice_lines.append(

            f"➤ High EC ({user_params['ec']:.2f}) — increase leaching."

        )



    if user_params['sar'] > 9:

        advice_lines.append(

            f"➤ High SAR ({user_params['sar']:.1f}) — apply gypsum."

        )



    if user_params['chloride'] > 350:

        advice_lines.append(

            f"➤ High Chloride — risk of leaf burn."

        )



    if user_params['ph'] > 8:

        advice_lines.append(

            f"➤ High pH ({user_params['ph']:.1f}) — use acidifying fertilizers."

        )



    if user_params['residual_chlorine'] > 0.5:

        advice_lines.append(

            f"➤ Residual chlorine too high — aerate water 24h."

        )



    if not advice_lines:

        advice_lines.append("➤ Water quality is good.")



    return status_text, status_emoji, safety_status, advice_lines





# -------------------------------------------------------------------

# ROUTES

# -------------------------------------------------------------------

@app.route("/")

def home():

    return render_template("index.html")



@app.route("/watertest", methods=["POST"])

def watertestt():



    # أخذ البيانات من النموذج HTML

    wilaya = request.form["wilaya"]

    params = {

        "ec": float(request.form["ec"]),

        "sar": float(request.form["sar"]),

        "chloride": float(request.form["chloride"]),

        "ph": float(request.form["ph"]),

        "e_coli": float(request.form["ecoli"]),

        "residual_chlorine": float(request.form["residual_chlorine"]),

        "no3": 10.0

    }



    # تنبؤ ML

    input_ml = pd.DataFrame([{

        'EC_dS_per_m': params["ec"],

        'pH': params["ph"],

        'SAR': params["sar"],

        'Cl_mg_per_L': params["chloride"],

        'NO3_mg_per_L': params["no3"]

    }])



    scaled = scaler.transform(input_ml)

    predicted_score = float(np.clip(mlp_model.predict(scaled)[0], 0, 100))



    # تصنيف وتوليد النصائح

    status_text, status_emoji, safety_status, advice_lines = classify_water_suitability(

        params, predicted_score

    )



    return render_template(

        "waterresult.html",

        wilaya=wilaya,

        predicted_score=round(predicted_score, 2),

        status_text=status_text,

        status_emoji=status_emoji,

        safety_status=safety_status,

        advice_lines=advice_lines

    )




# اتصال بقاعدة البيانات MySQL
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",     # ضع كلمة مرور MySQL إذا كانت موجودة
        database="agriculture"
    )

@app.route('/inscri', methods=['GET', 'POST'])
def inscrii():
    if request.method == 'POST':
        
        email = request.form['email']
        password = request.form['password']
        confirm = request.form['confirm']

        # تحقق من تطابق كلمة المرور
        if password != confirm:
            return "❌ Les mots de passe ne correspondent pas!"

        # تشفير كلمة المرور
        hashed_password = generate_password_hash(password)

        # إدخال البيانات في قاعدة البيانات
        db = get_db_connection()
        cursor = db.cursor()

        query = "INSERT INTO users (email, password) VALUES (%s, %s)"
        values = (email, hashed_password)

        cursor.execute(query, values)
        db.commit()

        cursor.close()
        db.close()

        return redirect(url_for('login'))

    return render_template('inscri.html')






@app.route('/login', methods=['GET', 'POST'])
def loginn():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        # التحقق من إدخال كلمة المرور فعلاً
        if not password or password.strip() == "":
            flash("❌ الرجاء إدخال كلمة المرور", "danger")
            return redirect('/login')

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
        user = cursor.fetchone()

        cursor.close()
        conn.close()

        # 1. هل يوجد الإيميل؟
        if not user:
            flash("❌ هذا البريد غير مسجّل", "danger")
            return redirect('/login')

        # 2. هل كلمة السر المدخلة صحيحة؟
        if not check_password_hash(user['PASSWORD'], password):
            flash("❌ كلمة المرور غير صحيحة", "danger")
            return redirect('/login')

        # 3. معلومات صحيحة
        session['user_id'] = user['id']
        session['email'] = user['email']

        flash("✔️ تسجيل الدخول ناجح", "success")
        return redirect('/compte')

    return render_template('login.html')








# باقي الصفحات الثابتة كما كانت

@app.route('/about')

def about():

    return render_template('about.html')



@app.route('/services')

def services():

    return render_template('services.html')



@app.route('/testimonials')

def testimonials():

    return render_template('testimonials.html')



@app.route('/contact')

def contact():

    return render_template('contact.html')



@app.route('/blog')

def blog():

    return render_template('blog.html')



@app.route('/inscription')

def inscription():

    return render_template('inscription.html')



@app.route('/inscri')

def inscri():

    return render_template('inscri.html')



@app.route('/login')

def login():

    return render_template('login.html')



@app.route('/compte')

def compte():

    return render_template('compte.html')



@app.route('/sol')

def sol():

    return render_template('sol.html')



@app.route('/water')

def water():

    return render_template('water.html')



@app.route('/service')

def service():

    return render_template('service.html')



@app.route('/pomme')

def pomme():

    return render_template('pomme.html')



@app.route('/abbricot')

def abbricot():

    return render_template('abbricot.html')



@app.route('/fig')

def fig():

    return render_template('fig.html')



@app.route('/peach')

def peach():

    return render_template('peach.html')



@app.route('/orange')

def orange():

    return render_template('orange.html')



@app.route('/roman')

def roman():

    return render_template('roman.html')



@app.route('/potato')

def potato():

    return render_template('potato.html')



@app.route('/pepper')

def pepper():

    return render_template('pepper.html')



@app.route('/lettuce')

def lettuce():

    return render_template('lettuce.html')



@app.route('/beans')

def beans():

    return render_template('beans.html')



@app.route('/tomato')

def tomato():

    return render_template('tomato.html')



@app.route('/dnjan')

def dnjan():

    return render_template('dnjan.html')



@app.route('/map')

def map():

    return render_template('map.html')



@app.route('/meteo')

def meteo():

    return render_template('meteo.html')



@app.route('/analyse')

def analyse():

    return render_template('analyse.html')



@app.route('/watertest')

def watertest():

    return render_template('watertest.html')



@app.route('/waterresult')

def waterresult():

    return render_template('waterresult.html')



@app.route('/profil')

def profil():

    return render_template('profil.html')



@app.route('/ask')

def ask():

    return render_template('ask.html')



@app.route('/help')

def help():

    return render_template('help.html')



@app.route('/notif')

def notif():

    return render_template('notif.html')

@app.route('/capteur')

def capteur():

    return render_template('capteur.html')

@app.route('/analysesoil')

def analysesoil():

    return render_template('analysesoil.html')

@app.route('/analysewater')

def analysewater():

    return render_template('analysewater.html')

@app.route('/guideme')

def guideme():

    return render_template('guideme.html')


@app.route('/conseil')

def conseil():

    return render_template('conseil.html')


@app.route('/poubel')

def poubel():

    return render_template('poubel.html')


@app.route('/organic')

def organic():

    return render_template('organic.html')

if __name__ == "__main__":

    app.run(debug=True, port=8080)