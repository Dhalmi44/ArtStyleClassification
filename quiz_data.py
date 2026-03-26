import random

questions = [
    {
        "question": "Which art movement is known for visible brush strokes and light effects?",
        "options": ["Baroque", "Impressionism", "Cubism", "Realism"],
        "answer": "Impressionism"
    },
    {
        "question": "Who is the founder of Cubism?",
        "options": ["Claude Monet", "Pablo Picasso", "Van Gogh", "Michelangelo"],
        "answer": "Pablo Picasso"
    },
    {
        "question": "Baroque art is known for?",
        "options": ["Soft colors", "Drama and contrast", "Geometric shapes", "Dots technique"],
        "answer": "Drama and contrast"
    }
]


def get_random_question():
    return random.choice(questions)
