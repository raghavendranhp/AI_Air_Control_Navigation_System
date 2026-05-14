import os
import streamlit as st
from dotenv import load_dotenv

import ui_components as ui
import inference as inference

def main() -> None:
    """
    executes the primary application logic, initializing the user interface
    and processing operator inputs to generate predictions and advisories.
    """
    #configure page settings
    st.set_page_config(
        page_title="seshat ai - air control system",
        layout="wide"
    )
    
    #load environment variables
    load_dotenv()
    
    ui.render_header()
    
    #attempt to load machine learning artifacts
    try:
        artifacts = inference.load_artifacts("models")
    except Exception as e:
        st.error(f"failed to load machine learning artifacts: {str(e)}")
        st.stop()
        
    with st.form("flight_input_form"):
        input_data = ui.render_input_form()
        submit_button = st.form_submit_button(label="analyze flight metrics")
        
    if submit_button:
        with st.spinner("executing predictive models..."):
            try:
                predictions = inference.run_predictions(input_data, artifacts)
            except Exception as e:
                st.error(f"error during prediction: {str(e)}")
                return
                
        ui.render_prediction_metrics(predictions)
        
        with st.spinner("generating formal advisory via large language model..."):
            try:
                advisory = inference.generate_advisory(input_data, predictions)
                ui.render_advisory_section(advisory)
            except Exception as e:
                st.error(f"failed to generate advisory: {str(e)}")

if __name__ == "__main__":
    main()
