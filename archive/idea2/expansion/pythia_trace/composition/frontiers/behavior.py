"""Fixed two-choice questions with both answer orders for every item."""


PREFIX = """Choose A or B. Give only the letter.

Which animal meows?
A. Cat
B. Dog
Answer: A

What is 2 + 2?
A. 3
B. 4
Answer: B

"""

# Country, capital, another city in the same country.
CAPITALS = (
    ('France', 'Paris', 'Lyon'),
    ('Germany', 'Berlin', 'Munich'),
    ('Italy', 'Rome', 'Milan'),
    ('Spain', 'Madrid', 'Barcelona'),
    ('Portugal', 'Lisbon', 'Porto'),
    ('Greece', 'Athens', 'Patras'),
    ('Ireland', 'Dublin', 'Cork'),
    ('the United Kingdom', 'London', 'Manchester'),
    ('Austria', 'Vienna', 'Salzburg'),
    ('Poland', 'Warsaw', 'Krakow'),
    ('Norway', 'Oslo', 'Bergen'),
    ('Sweden', 'Stockholm', 'Gothenburg'),
    ('Denmark', 'Copenhagen', 'Aarhus'),
    ('Finland', 'Helsinki', 'Turku'),
    ('Canada', 'Ottawa', 'Toronto'),
    ('Mexico', 'Mexico City', 'Monterrey'),
    ('Argentina', 'Buenos Aires', 'Rosario'),
    ('Peru', 'Lima', 'Cusco'),
    ('Chile', 'Santiago', 'Valparaiso'),
    ('Brazil', 'Brasilia', 'Rio de Janeiro'),
    ('Ghana', 'Accra', 'Kumasi'),
    ('Kenya', 'Nairobi', 'Mombasa'),
    ('Nigeria', 'Abuja', 'Lagos'),
    ('Morocco', 'Rabat', 'Casablanca'),
    ('Japan', 'Tokyo', 'Osaka'),
    ('China', 'Beijing', 'Shanghai'),
    ('India', 'New Delhi', 'Mumbai'),
    ('South Korea', 'Seoul', 'Busan'),
    ('Thailand', 'Bangkok', 'Phuket'),
    ('Vietnam', 'Hanoi', 'Ho Chi Minh City'),
    ('Australia', 'Canberra', 'Sydney'),
    ('New Zealand', 'Wellington', 'Auckland'),
)

# Sentence, ambiguous word, intended meaning, alternative meaning.
SENSES = (
    ('She deposited cash at the bank.', 'bank', 'financial institution', 'river edge'),
    ('He swung the bat at the ball.', 'bat', 'sports equipment', 'flying mammal'),
    ('The tree had rough bark.', 'bark', 'outer covering', 'dog sound'),
    ('The crane lifted a steel beam.', 'crane', 'machine', 'bird'),
    ('A mouse ate the cheese.', 'mouse', 'rodent', 'computer device'),
    ('She found a pearl in a shell.', 'shell', 'hard casing', 'command interpreter'),
    ('The seal swam through the ice.', 'seal', 'marine animal', 'official stamp'),
    ('The train arrived at the station.', 'train', 'rail vehicle', 'dress fabric'),
    ('They watched a tennis match.', 'match', 'competition', 'fire starter'),
    ('A star twinkled in the night sky.', 'star', 'light in the sky', 'celebrity'),
    ('In spring the flowers bloom.', 'spring', 'season', 'metal coil'),
    ('The suit fit him perfectly.', 'suit', 'clothing', 'legal case'),
    ('The children played in the park.', 'park', 'green space', 'leave a car'),
    ('He wound his watch to keep it ticking.', 'watch', 'timepiece', 'observe'),
    ('They spread jam on toast.', 'jam', 'fruit spread', 'traffic blockage'),
    ('She used a ruler to measure the page.', 'ruler', 'measuring tool', 'monarch'),
    ('There was a tear in his eye.', 'tear', 'drop of liquid', 'rip'),
    ('The sun gave off bright light.', 'light', 'illumination', 'low weight'),
    ('The violinist drew the bow across the strings.', 'bow', 'musical tool', 'front of a ship'),
    ('A wave crashed on the beach.', 'wave', 'moving water', 'hand gesture'),
    ('She rang the bell at the front desk.', 'bell', 'sound maker', 'flower shape'),
    ('The pitcher threw a fastball.', 'pitcher', 'baseball player', 'water jug'),
    ('Our boat sailed into the port.', 'port', 'harbor', 'computer socket'),
    ('The pilot landed the plane.', 'plane', 'aircraft', 'flat surface'),
    ('He turned the key in the lock.', 'key', 'door opener', 'musical scale'),
    ('She answered the phone call.', 'call', 'conversation', 'referee decision'),
    ('The rock band played a concert.', 'band', 'music group', 'strip of material'),
    ('Her wedding ring was made of gold.', 'ring', 'jewelry', 'phone sound'),
    ('The dog wagged its tail.', 'tail', 'body part', 'end of a queue'),
    ('The coach taught the team a new play.', 'coach', 'trainer', 'bus'),
    ('The palm of his hand was wet.', 'palm', 'part of a hand', 'tropical tree'),
    ('The fan cheered for the team.', 'fan', 'supporter', 'cooling device'),
)


def problems():
    for country, capital, city in CAPITALS:
        yield 'fact', f'What is the capital of {country}?', capital, city
    # In each operation, half the distractors are higher and half are lower.
    for i in range(16):
        a, b = 3 + i % 4, 6 + i // 4
        offset = (-1, 1, 2, -2)[i % 4]
        yield 'reasoning', f'What is {a} + {b}?', str(a + b), str(a + b + offset)
        difference = a + 10 - b
        yield 'reasoning', f'What is {a + 10} - {b}?', str(difference), str(difference - offset)
    for sentence, word, meaning, alternative in SENSES:
        yield 'semantic', f'{sentence} What does "{word}" mean here?', meaning, alternative


def records():
    rows = []
    for index, (family, stem, answer, distractor) in enumerate(problems()):
        item = f'{family}-{index % 32:02d}'
        for order in (0, 1):
            # Counterbalance both letters within each family and arithmetic operation.
            correct = 'AB'[(index // 2 + order) % 2]
            a, b = (answer, distractor) if correct == 'A' else (distractor, answer)
            prompt = f'{PREFIX}{stem}\nA. {a}\nB. {b}\nAnswer:'
            rows.append(dict(id=f'{item}-{order}', family=family, item=item,
                             order=order, prompt=prompt, correct=correct))
    return rows
