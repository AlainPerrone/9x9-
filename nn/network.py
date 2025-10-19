import numpy as np

class SimpleNN:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        """
        Initialisation du réseau.
        - input_size: 9 (pour notre grille 3x3)
        - hidden_size: Nombre de neurones dans la couche cachée (ex: 10)
        - output_size: 9 (probabilité pour chaque case d'être la prochaine)
        """
        self.lr = learning_rate

        # Initialisation aléatoire des poids et biais
        # Couche 1 (Entrée -> Cachée)
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))

        # Couche 2 (Cachée -> Sortie)
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))

    def relu(self, x):
        """Fonction d'activation ReLU"""
        return np.maximum(0, x)

    def softmax(self, x):
        """Fonction d'activation Softmax (pour les probabilités de sortie)"""
        # np.max(x) est pour la stabilité numérique, évite les très grands nombres
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward(self, X):
        """
        Propagation avant : Calcule la prédiction.
        X -> (Couche 1) -> ReLU -> (Couche 2) -> Softmax -> Prédiction
        """
        # Étape 1: Entrée -> Couche cachée
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)

        # Étape 2: Couche cachée -> Sortie
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.softmax(self.Z2) # Probabilités de sortie
        
        return self.A2

    def compute_loss(self, y_pred, y_true):
        """
        Calcul de la perte (Cross-Entropy).
        Mesure à quel point la prédiction (y_pred) est éloignée de la réalité (y_true).
        """
        # Ajout d'un petit epsilon pour éviter log(0)
        epsilon = 1e-12
        m = y_true.shape[0] # Nombre d'exemples
        log_likelihood = -np.log(y_pred[range(m), np.argmax(y_true, axis=1)] + epsilon)
        loss = np.sum(log_likelihood) / m
        return loss

    def backward(self, X, Y_true):
        """
        Rétropropagation : Calcule les "erreurs" (gradients) pour chaque poids.
        C'est le cœur de l'apprentissage.
        """
        m = X.shape[0] # Nombre d'exemples d'entraînement

        # 1. Calcul du gradient pour la couche de sortie (Softmax + Cross-Entropy)
        dZ2 = self.A2 - Y_true

        # 2. Gradients pour W2 et b2
        self.dW2 = np.dot(self.A1.T, dZ2) / m
        self.db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        # 3. Propagation du gradient vers la couche cachée
        dA1 = np.dot(dZ2, self.W2.T)
        
        # 4. Gradient pour la couche cachée (en passant par ReLU)
        dZ1 = dA1 * (self.Z1 > 0) # Dérivée de ReLU

        # 5. Gradients pour W1 et b1
        self.dW1 = np.dot(X.T, dZ1) / m
        self.db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    def update_params(self):
        """
        Mise à jour des poids (Gradient Descent).
        On "corrige" les poids en utilisant les gradients calculés.
        """
        self.W1 -= self.lr * self.dW1
        self.b1 -= self.lr * self.db1
        self.W2 -= self.lr * self.dW2
        self.b2 -= self.lr * self.db2