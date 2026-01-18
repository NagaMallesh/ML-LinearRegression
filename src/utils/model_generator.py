from ..models.rent_prediction_model import RentPredictionModel

class ModelGenerator:
    """Factory class to generate and manage different types of models."""
    
    def __init__(self):
        self.models = {}
        
    def create_leasing_rent_model(self, model_name="default_rent_model"):
        """Create and return a leasing rent model."""
        model = RentPredictionModel()
        self.models[model_name] = model
        return model
        
    def get_model(self, model_name):
        """Get a previously created model by name."""
        return self.models.get(model_name, None)
        
    def list_models(self):
        """List all created models."""
        return list(self.models.keys())
        
    def run_rent_prediction_demo(self):
        """Run a complete demonstration of the rent prediction model."""
        print("Creating and running rent prediction model...")
        rent_model = self.create_leasing_rent_model("demo_model")
        rent_model.run_complete_analysis()