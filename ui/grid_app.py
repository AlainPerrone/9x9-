import tkinter as tk

class GridApp:
    def __init__(self, root, game_logic):
        self.root = root
        self.logic = game_logic
        self.buttons = []
        
        frame = tk.Frame(root)
        frame.pack()

        for i in range(9):
            row = i // 3
            col = i % 3
            button = tk.Button(frame, text="", width=10, height=5, bg="white",
                               command=lambda i=i: self.on_click(i))
            button.grid(row=row, column=col, padx=5, pady=5)
            self.buttons.append(button)
            
        self.prediction_label = tk.Label(root, text="Cliquez pour commencer", font=("Arial", 12))
        self.prediction_label.pack(pady=10)

    def on_click(self, index):
        
        old_prediction = self.logic.current_prediction
        old_black_square = self.logic.current_black_square
        
        if old_prediction is not None and old_prediction != old_black_square:
             if self.buttons[old_prediction]['state'] == 'normal':
                self.buttons[old_prediction].config(bg="white")
        
        update_info = self.logic.handle_click(index)
        
        clicked_index = update_info["clicked_index"]
        previous_black_square = update_info["previous_black_square"]
        outcome = update_info["outcome"]
        new_prediction = update_info["new_prediction"]

        if previous_black_square is not None:
            self.buttons[previous_black_square].config(bg="white")
        
        self.buttons[clicked_index].config(state="disabled")
        
        if outcome == "first_click":
            self.set_final_color(clicked_index, "black")
        elif outcome == "correct":
            self.buttons[clicked_index].config(bg="green")
            self.root.after(1000, lambda: self.set_final_color(clicked_index, "black"))
        elif outcome == "incorrect":
            self.buttons[clicked_index].config(bg="red")
            self.root.after(1000, lambda: self.set_final_color(clicked_index, "black"))

        self.prediction_label.config(text=f"Prédiction : Case {new_prediction + 1}")
        
        current_black_square = self.logic.current_black_square 
        
        if new_prediction != current_black_square:
            if self.buttons[new_prediction]['state'] == 'normal':
                self.buttons[new_prediction].config(bg="blue")

    def set_final_color(self, index, color):
        self.buttons[index].config(bg=color, state="normal")