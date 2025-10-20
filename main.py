import tkinter as tk
from nn.network import SimpleNN
from ui.grid_app import GridApp
from core.game_logic import GameLogic

INPUT_DIM = 9   
HIDDEN_DIM = 10 
OUTPUT_DIM = 9  
LR = 0.1        

def main():
    neural_net = SimpleNN(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, learning_rate=LR)
    
    game_logic = GameLogic(neural_net) 

    main_window = tk.Tk()
    app = GridApp(main_window, game_logic) 

    main_window.mainloop()

if __name__ == "__main__":
    main()