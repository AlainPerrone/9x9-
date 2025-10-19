import tkinter as tk
import numpy as np

class GridApp:
    def __init__(self, root, nn):
      
        self.root = root
        self.nn = nn
        
        self.buttons = []
        self.click_history = [] 
        self.grid_state = 0
        
        frame = tk.Frame(root)
        frame.pack()

    
        for i in range(9):
            row = i // 3
            col = i % 3
            button = tk.Button(frame, text="", width=10, height=5, bg="white",
                               command=lambda i=i: self.on_click(i))
            button.grid(row=row, column=col, padx=5, pady=5)
            self.buttons.append(button)
      

    def on_click(self, index):
        """Appelée à chaque clic de l'utilisateur."""
        
        self.reset_prediction_colors() 
         
        self.buttons[index].config(bg="black") 
        self.grid_state = index

      
        current_click_one_hot = np.zeros(9)
        current_click_one_hot[index] = 1
        self.click_history.append(current_click_one_hot)


    def train_and_predict(self):
        """Relance l'apprentissage et affiche la nouvelle prédiction."""
        
       #renvoi rien pour l instant (tjr la meme case)

    def reset_prediction_colors(self):
        """Remet en blanc les cases de prédiction (bleues)."""
        for i in range(9):
            self.buttons[i].config(bg="white")