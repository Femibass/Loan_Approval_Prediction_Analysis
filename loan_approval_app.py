import gradio as gr
import pandas as pd
import joblib
import pickle

def predict_loan_approval(gender, married, dependents, education, self_employed,
                        applicant_income, coapplicant_income, loan_amount,
                        loan_term, credit_history, property_area):
    try:

        #with  open('loan_approval_model.pkl', 'rb') as file:
        #    model = pickle.load(file)
        model = joblib.load('loan_approval_model.pkl')

        input_data = pd.DataFrame({
            'Gender': [1 if gender == 'Male' else 0],
            'Married': [1 if married == 'Yes' else 0],
            'Dependents': [1 if dependents == 'Yes' else 0],
            'Education': [1 if education == 'Not Graduate' else 0],
            'Self_Employed': [1 if self_employed == 'Yes' else 0],
            'ApplicantIncome': [float(applicant_income)],
            'CoapplicantIncome': [float(coapplicant_income)],
            'LoanAmount': [float(loan_amount)],
            'Loan_Amount_Term': [float(loan_term)],
            'Credit_History': [1 if credit_history == 'Paid last Loan' else 0],
            'Property_Area': [0 if property_area == 'Rural' else (1 if property_area == 'Semiurban' else 2)]
        })
        print(input_data)
        prediction = model.predict(input_data)
        return "Loan Approved ✔️" if prediction[0] == 1 else "Loan Not Approved ❌"
        
    except Exception as e:
        return f"Error: {str(e)}"

with gr.Blocks() as demo:
    gr.Markdown("# Credit Risk Assessment Dashboard")
    gr.Markdown("## Predictive Analytics for Loan Decision Making")
    gr.Markdown("This dashboard provides a comprehensive overview of loan approval predictions using machine learning algorithms"
                " to assess credit risk and support informed lending decisions.")
    gr.Markdown("### Developed by: [Femi Abass](https://github.com/Femibass)")
    
    with gr.Row():
        with gr.Column():
            gender = gr.Radio(["Male", "Female"], label="Gender")
            married = gr.Radio(["Yes", "No"], label="Married")
            dependents = gr.Radio(["Yes", "No"], label="Dependents")
            education = gr.Radio(["Graduate", "Not Graduate"], label="Education")
            self_employed = gr.Radio(["Yes", "No"], label="Self Employed")
            
        with gr.Column():
            applicant_income = gr.Textbox(placeholder="Enter applicant income", label="Applicant Income")
            coapplicant_income = gr.Textbox(placeholder="Enter Co-applicant income", label="Co-applicant Income")
            loan_amount = gr.Textbox(placeholder="Enter loan amount", label="Loan Amount")
            loan_term = gr.Dropdown(["2", "4", "6", "8", "10"], label="Loan Term (months)")
            credit_history = gr.Radio(["Paid last Loan", "Did not pay last Loan"], 
                                   label="Credit History")
            property_area = gr.Dropdown(["Rural", "Semiurban", "Urban"], 
                                     label="Property Area")
    
    submit_btn = gr.Button("Predict")
    output = gr.Label(label="Prediction")
    
    submit_btn.click(
        fn=predict_loan_approval,
        inputs=[gender, married, dependents, education, self_employed,
               applicant_income, coapplicant_income, loan_amount,
               loan_term, credit_history, property_area],
        outputs=output
    )

if __name__ == "__main__":
    demo.launch(share=True)
