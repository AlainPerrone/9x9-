import numpy as np

class GameLogic:
    def __init__(self, nn):
        self.nn = nn
        self.click_history = []
        self.current_black_square = None
        self.current_prediction = None

    def handle_click(self, index):
        previous_prediction = self.current_prediction
        previous_black_square = self.current_black_square
        
        click_one_hot = np.zeros(9)
        click_one_hot[index] = 1
        self.click_history.append(click_one_hot)

        if previous_prediction is None:
            outcome = "first_click"
        elif index == previous_prediction:
            outcome = "correct"
        else:
            outcome = "incorrect"
        
        self.current_black_square = index 
        
        predicted_index = self.train_and_predict()
        self.current_prediction = predicted_index
        
        return {
            "previous_black_square": previous_black_square,
            "clicked_index": index,
            "outcome": outcome,
            "new_prediction": self.current_prediction
        }

    def train_and_predict(self):
            """
            Entraîne le réseau sur tout l'historique et prédit le coup suivant.
            """
            
            if len(self.click_history) < 2:
                return np.random.randint(0, 9) 


            X_train = np.array(self.click_history[:-1])
            Y_train = np.array(self.click_history[1:])
            
            epochs = 100 
            
            for _ in range(epochs):
                # A. Propagation avant : "Qu'est-ce que le réseau PRÉDIT ?"
                Y_pred = self.nn.forward(X_train) 
                
                # B. Rétropropagation : "Quelle est l'ERREUR et qui est responsable ?"
                self.nn.backward(X_train, Y_train)
                
                # C. Mise à jour : "Corriger les poids du réseau"
                self.nn.update_params()
            
            # 4. Faire la VRAIE prédiction pour le futur
            # On prend le DERNIER clic de l'utilisateur comme input
            last_click = self.click_history[-1].reshape(1, 9) # (1, 9) = 1 échantillon, 9 features
            
            # On fait une passe avant (forward) avec ce dernier clic
            prediction_probabilities = self.nn.forward(last_click)
            
            # 5. On prend l'index de la probabilité la plus haute
            predicted_index = np.argmax(prediction_probabilities)
            
            return int(predicted_index)