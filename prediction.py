def make_predictions(model, new_data):
 predictions=model.predict(new_data)
 return predictions
def prepare_prediction_results(new_data,predictions):
 results=new_data.copy()
 results["prediction"]=predictions
 return results