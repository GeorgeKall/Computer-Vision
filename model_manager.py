
import torch
from training.model_class import MyModel


class ModelManager:

    def __init__(self):

        self.models = {
            "Gesture Model 1": {
                "path": "data/model.pkl",
                "task": "multiclass_classification",
                "class_labels": [
                    "1",
                    "2",
                    "3",
                    "4",
                    "5"
                ],
                "show_class_confidence": True,
                "description": "Hand gesture recognition model."
            }
        }

        self.current_name = None
        self.current_model = None

        self.load("Gesture Model 1")

    def load(self, model_name):

        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")

        config = self.models[model_name]

        model = MyModel()

        state_dict = torch.load(
            config["path"],
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(state_dict)
        model.eval()

        self.current_model = model
        self.current_name = model_name

    def predict(self, data_tensor):

        with torch.no_grad():

            output = self.current_model(data_tensor)

            # Current model is a multiclass classifier.
            probabilities = torch.softmax(output, dim=1)

            prediction_index = torch.argmax(
                probabilities,
                dim=1
            ).item()

            confidence_scores = probabilities[0].tolist()

        return prediction_index + 1, confidence_scores

    def get_info(self):
        return self.models[self.current_name]

    def get_available_models(self):
        return list(self.models.keys())
