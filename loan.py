# ==========================================
# Flask Loan Prediction ML Project
# File Name: loan.py
# ==========================================

from flask import Flask, request, render_template_string
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ==========================================
# Flask App
# ==========================================

app = Flask(__name__)

# ==========================================
# Dataset
# ==========================================

data = {
    'income': [25000,18000,40000,15000,35000,28000,12000,45000,22000,30000,50000,14000],
    'loan_amount': [100000,120000,150000,90000,110000,95000,85000,160000,100000,130000,200000,75000],
    'credit_history': [1,0,1,0,1,1,0,1,0,1,1,0],
    'employment_years': [5,2,8,1,6,4,1,10,3,5,12,1],
    'existing_loans': [1,2,0,3,1,1,4,0,2,1,0,5],
    'credit_score': [720,580,760,500,700,690,450,780,600,710,800,420],
    'loan_status': ['Approved','Rejected','Approved','Rejected','Approved','Approved','Rejected','Approved','Rejected','Approved','Approved','Rejected']
}

df = pd.DataFrame(data)

# ==========================================
# ML Training
# ==========================================

X = df[['income',
        'loan_amount',
        'credit_history',
        'employment_years',
        'existing_loans',
        'credit_score']]

y = df['loan_status']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# Credit Score Function
# ==========================================

def calculate_credit_score(
    income,
    employment_years,
    existing_loans,
    credit_history
):

    score = 300

    score += income // 200
    score += employment_years * 20
    score -= existing_loans * 30

    if credit_history == 1:
        score += 150
    else:
        score -= 80

    if score > 850:
        score = 850

    if score < 300:
        score = 300

    return int(score)

# ==========================================
# HTML
# ==========================================

HTML = """

<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>Loan Prediction ML App</title>

<style>

*{
    margin:0;
    padding:0;
    box-sizing:border-box;
    font-family:Arial;
}

body{
    background:linear-gradient(to right,#141e30,#243b55);
    min-height:100vh;
    display:flex;
    justify-content:center;
    align-items:center;
}

.container{
    width:450px;
    background:white;
    padding:30px;
    border-radius:15px;
    box-shadow:0 0 20px rgba(0,0,0,0.3);
}

h1{
    text-align:center;
    margin-bottom:20px;
    color:#243b55;
}

.input-box{
    margin-bottom:15px;
}

label{
    display:block;
    margin-bottom:5px;
    font-weight:bold;
}

input,select{
    width:100%;
    padding:10px;
    border-radius:8px;
    border:1px solid #ccc;
}

button{
    width:100%;
    padding:12px;
    background:#243b55;
    color:white;
    border:none;
    border-radius:8px;
    cursor:pointer;
    font-size:16px;
}

button:hover{
    background:#141e30;
}

.result{
    margin-top:20px;
    text-align:center;
}

.approved{
    color:green;
    font-size:26px;
    font-weight:bold;
}

.rejected{
    color:red;
    font-size:26px;
    font-weight:bold;
}

.score{
    margin-top:15px;
    font-size:22px;
    color:#243b55;
    font-weight:bold;
}

</style>

</head>

<body>

<div class="container">

<h1>Loan Prediction System</h1>

<form method="POST" id="loanForm">

<div class="input-box">
<label>Monthly Income</label>
<input type="number" name="income" required>
</div>

<div class="input-box">
<label>Loan Amount</label>
<input type="number" name="loan_amount" required>
</div>

<div class="input-box">
<label>Credit History</label>

<select name="credit_history">

<option value="1">Good</option>
<option value="0">Bad</option>

</select>

</div>

<div class="input-box">
<label>Employment Years</label>
<input type="number" name="employment_years" required>
</div>

<div class="input-box">
<label>Existing Loans</label>
<input type="number" name="existing_loans" required>
</div>

<button type="submit">
Predict Loan
</button>

</form>

{% if prediction %}

<div class="result">

{% if prediction == 'Approved' %}

<div class="approved">
Loan Approved
</div>

{% else %}

<div class="rejected">
Loan Rejected
</div>

{% endif %}

<div class="score">
Credit Score: {{ credit_score }}
</div>

</div>

{% endif %}

</div>

<script>

const form = document.getElementById("loanForm");

form.addEventListener("submit", function(e){

    let income =
    document.querySelector('input[name="income"]').value;

    let loan =
    document.querySelector('input[name="loan_amount"]').value;

    if(income <= 0 || loan <= 0){

        alert("Income and Loan Amount must be greater than 0");

        e.preventDefault();
    }

});

</script>

</body>
</html>

"""

# ==========================================
# Flask Route
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    credit_score = None

    if request.method == "POST":

        income = int(request.form["income"])
        loan_amount = int(request.form["loan_amount"])
        credit_history = int(request.form["credit_history"])
        employment_years = int(request.form["employment_years"])
        existing_loans = int(request.form["existing_loans"])

        # Calculate Credit Score

        credit_score = calculate_credit_score(
            income,
            employment_years,
            existing_loans,
            credit_history
        )

        # ML Prediction

        features = np.array([[
            income,
            loan_amount,
            credit_history,
            employment_years,
            existing_loans,
            credit_score
        ]])

        prediction = model.predict(features)[0]

    return render_template_string(
        HTML,
        prediction=prediction,
        credit_score=credit_score
    )

# ==========================================
# Vercel Entry Point
# ==========================================

app = app

# ==========================================
# Local Run
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)