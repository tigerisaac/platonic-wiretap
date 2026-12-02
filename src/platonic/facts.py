"""Built-in 1-hop fact set (~480 facts, 8 relations) plus a loader for larger relation JSON files.

Every relation has several templates. Template 0 is the *primary* one, used for the recall
filter and for swap evaluation; the extra templates only add calibration keys for the fit
(same subjects, different contexts), which matters when N is small relative to d.

`landmark_country` + `country_capital` compose into the 2-hop prompts for Track 1 Phase 1.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Fact:
    relation: str
    subject: str
    answers: list[str]  # first is canonical, rest are accepted aliases


@dataclass
class Relation:
    name: str
    templates: list[str]  # each contains exactly one "{}"
    facts: list[Fact] = field(default_factory=list)
    # False for relations whose answers are guessable from a small label set (continent, sport,
    # instrument...): their keys still calibrate the map, but they are never scored as swaps.
    swap_eligible: bool = True
    # Few-shot demonstrations prepended to every prompt (same template). Base models such as
    # SmolLM3 otherwise drift into quiz formats ("___.\n1) France") or non-answers.
    demos: list[Fact] = field(default_factory=list)

    def prompt(self, subject: str, t: int = 0) -> str:
        tpl = self.templates[t]
        prefix = "".join(f"{tpl.format(d.subject)} {d.answers[0]}.\n" for d in self.demos)
        return prefix + tpl.format(subject)

    def set_demos(self, k: int) -> None:
        """Move the first k facts with mutually distinct answers out of the dataset into the prefix."""
        demos, seen = [], set()
        for f in self.facts:
            if len(demos) == k:
                break
            if f.answers[0].lower() not in seen:
                demos.append(f)
                seen.add(f.answers[0].lower())
        self.demos = demos
        self.facts = [f for f in self.facts if f not in demos]


def _rel(name: str, templates: list[str], rows: str) -> Relation:
    r = Relation(name, templates)
    for line in rows.strip().splitlines():
        subj, ans = line.split("\t")
        r.facts.append(Fact(name, subj.strip(), [a.strip() for a in ans.split("|")]))
    return r


COUNTRY_CAPITAL = """
France	Paris
Germany	Berlin
Italy	Rome
Spain	Madrid
Portugal	Lisbon
the United Kingdom	London
Ireland	Dublin
the Netherlands	Amsterdam
Belgium	Brussels
Austria	Vienna
Switzerland	Bern|Berne
Poland	Warsaw
the Czech Republic	Prague
Hungary	Budapest
Greece	Athens
Sweden	Stockholm
Norway	Oslo
Finland	Helsinki
Denmark	Copenhagen
Iceland	Reykjavik
Russia	Moscow
Ukraine	Kyiv|Kiev
Romania	Bucharest
Bulgaria	Sofia
Serbia	Belgrade
Croatia	Zagreb
Slovakia	Bratislava
Slovenia	Ljubljana
Estonia	Tallinn
Latvia	Riga
Lithuania	Vilnius
Belarus	Minsk
Albania	Tirana
Armenia	Yerevan
Azerbaijan	Baku
Cyprus	Nicosia
Malta	Valletta
Turkey	Ankara
Egypt	Cairo
Kenya	Nairobi
Nigeria	Abuja
Ethiopia	Addis Ababa
Ghana	Accra
Morocco	Rabat
Algeria	Algiers
Tunisia	Tunis
Senegal	Dakar
Uganda	Kampala
Zimbabwe	Harare
Angola	Luanda
Sudan	Khartoum
Libya	Tripoli
Tanzania	Dodoma
Zambia	Lusaka
Mozambique	Maputo
Madagascar	Antananarivo
Rwanda	Kigali
Somalia	Mogadishu
Mali	Bamako
Cameroon	Yaounde
South Africa	Pretoria|Cape Town
Japan	Tokyo
China	Beijing
South Korea	Seoul
North Korea	Pyongyang
India	New Delhi|Delhi
Pakistan	Islamabad
Bangladesh	Dhaka
Thailand	Bangkok
Vietnam	Hanoi
Indonesia	Jakarta
the Philippines	Manila
Malaysia	Kuala Lumpur
Nepal	Kathmandu
Afghanistan	Kabul
Iran	Tehran
Iraq	Baghdad
Syria	Damascus
Saudi Arabia	Riyadh
Israel	Jerusalem
Jordan	Amman
Lebanon	Beirut
Qatar	Doha
Mongolia	Ulaanbaatar|Ulan Bator
Cambodia	Phnom Penh
Myanmar	Naypyidaw|Naypyitaw|Nay Pyi Taw
Kazakhstan	Astana|Nur-Sultan
Uzbekistan	Tashkent
the United States	Washington
Canada	Ottawa
Mexico	Mexico City
Cuba	Havana
Brazil	Brasilia
Argentina	Buenos Aires
Chile	Santiago
Peru	Lima
Colombia	Bogota
Venezuela	Caracas
Ecuador	Quito
Bolivia	La Paz|Sucre
Uruguay	Montevideo
Paraguay	Asuncion
Jamaica	Kingston
Costa Rica	San Jose
Honduras	Tegucigalpa
Nicaragua	Managua
Haiti	Port-au-Prince
the Dominican Republic	Santo Domingo
Australia	Canberra
New Zealand	Wellington
Fiji	Suva
"""

US_STATE_CAPITAL = """
Alabama	Montgomery
Alaska	Juneau
Arizona	Phoenix
Arkansas	Little Rock
California	Sacramento
Colorado	Denver
Connecticut	Hartford
Delaware	Dover
Florida	Tallahassee
Georgia	Atlanta
Hawaii	Honolulu
Idaho	Boise
Illinois	Springfield
Indiana	Indianapolis
Iowa	Des Moines
Kansas	Topeka
Kentucky	Frankfort
Louisiana	Baton Rouge
Maine	Augusta
Maryland	Annapolis
Massachusetts	Boston
Michigan	Lansing
Minnesota	Saint Paul|St Paul
Mississippi	Jackson
Missouri	Jefferson City
Montana	Helena
Nebraska	Lincoln
Nevada	Carson City
New Hampshire	Concord
New Jersey	Trenton
New Mexico	Santa Fe
New York	Albany
North Carolina	Raleigh
North Dakota	Bismarck
Ohio	Columbus
Oklahoma	Oklahoma City
Oregon	Salem
Pennsylvania	Harrisburg
Rhode Island	Providence
South Carolina	Columbia
South Dakota	Pierre
Tennessee	Nashville
Texas	Austin
Utah	Salt Lake City
Vermont	Montpelier
Virginia	Richmond
Washington	Olympia
West Virginia	Charleston
Wisconsin	Madison
Wyoming	Cheyenne
"""

ELEMENT_SYMBOL = """
hydrogen	H
helium	He
lithium	Li
beryllium	Be
boron	B
carbon	C
nitrogen	N
oxygen	O
fluorine	F
neon	Ne
sodium	Na
magnesium	Mg
aluminium	Al
silicon	Si
phosphorus	P
sulfur	S
chlorine	Cl
argon	Ar
potassium	K
calcium	Ca
scandium	Sc
titanium	Ti
vanadium	V
chromium	Cr
manganese	Mn
iron	Fe
cobalt	Co
nickel	Ni
copper	Cu
zinc	Zn
gallium	Ga
germanium	Ge
arsenic	As
selenium	Se
bromine	Br
krypton	Kr
rubidium	Rb
strontium	Sr
zirconium	Zr
palladium	Pd
silver	Ag
cadmium	Cd
tin	Sn
antimony	Sb
iodine	I
xenon	Xe
cesium	Cs
barium	Ba
lanthanum	La
neodymium	Nd
tungsten	W
platinum	Pt
gold	Au
mercury	Hg
lead	Pb
bismuth	Bi
radon	Rn
radium	Ra
uranium	U
plutonium	Pu
"""

BOOK_AUTHOR = """
1984	George Orwell
Animal Farm	George Orwell
Pride and Prejudice	Jane Austen
Sense and Sensibility	Jane Austen
Moby-Dick	Herman Melville
War and Peace	Leo Tolstoy
Anna Karenina	Leo Tolstoy
Crime and Punishment	Fyodor Dostoevsky|Fyodor Dostoyevsky
The Brothers Karamazov	Fyodor Dostoevsky|Fyodor Dostoyevsky
Ulysses	James Joyce
The Great Gatsby	F. Scott Fitzgerald|Scott Fitzgerald
To Kill a Mockingbird	Harper Lee
The Catcher in the Rye	J. D. Salinger
Brave New World	Aldous Huxley
Fahrenheit 451	Ray Bradbury
The Hobbit	J. R. R. Tolkien
The Lord of the Rings	J. R. R. Tolkien
Don Quixote	Miguel de Cervantes|Cervantes
One Hundred Years of Solitude	Gabriel Garcia Marquez
Frankenstein	Mary Shelley
Dracula	Bram Stoker
Jane Eyre	Charlotte Bronte
Wuthering Heights	Emily Bronte
Great Expectations	Charles Dickens
Oliver Twist	Charles Dickens
A Tale of Two Cities	Charles Dickens
Les Miserables	Victor Hugo
The Count of Monte Cristo	Alexandre Dumas
The Three Musketeers	Alexandre Dumas
Madame Bovary	Gustave Flaubert
The Old Man and the Sea	Ernest Hemingway
A Farewell to Arms	Ernest Hemingway
The Grapes of Wrath	John Steinbeck
Of Mice and Men	John Steinbeck
Lolita	Vladimir Nabokov
Catch-22	Joseph Heller
Slaughterhouse-Five	Kurt Vonnegut
The Adventures of Huckleberry Finn	Mark Twain
The Adventures of Tom Sawyer	Mark Twain
Alice's Adventures in Wonderland	Lewis Carroll
The Picture of Dorian Gray	Oscar Wilde
Heart of Darkness	Joseph Conrad
Mrs Dalloway	Virginia Woolf
To the Lighthouse	Virginia Woolf
The Metamorphosis	Franz Kafka
The Trial	Franz Kafka
The Stranger	Albert Camus
The Little Prince	Antoine de Saint-Exupery
Beloved	Toni Morrison
The Handmaid's Tale	Margaret Atwood
Dune	Frank Herbert
Foundation	Isaac Asimov
Neuromancer	William Gibson
The Shining	Stephen King
Harry Potter and the Philosopher's Stone	J. K. Rowling
The Da Vinci Code	Dan Brown
The Road	Cormac McCarthy
The Odyssey	Homer
The Iliad	Homer
The Divine Comedy	Dante Alighieri|Dante
The Prince	Niccolo Machiavelli|Machiavelli
Leviathan	Thomas Hobbes
On the Origin of Species	Charles Darwin
The Wealth of Nations	Adam Smith
Das Kapital	Karl Marx
A Brief History of Time	Stephen Hawking
The Art of War	Sun Tzu
Gulliver's Travels	Jonathan Swift
Robinson Crusoe	Daniel Defoe
Treasure Island	Robert Louis Stevenson
The Jungle Book	Rudyard Kipling
The Time Machine	H. G. Wells
The War of the Worlds	H. G. Wells
Twenty Thousand Leagues Under the Sea	Jules Verne
Around the World in Eighty Days	Jules Verne
Things Fall Apart	Chinua Achebe
Lord of the Flies	William Golding
The Bell Jar	Sylvia Plath
On the Road	Jack Kerouac
Atlas Shrugged	Ayn Rand
Gone with the Wind	Margaret Mitchell
Little Women	Louisa May Alcott
Middlemarch	George Eliot
"""

LANDMARK_COUNTRY = """
The Eiffel Tower	France
The Louvre	France
The Palace of Versailles	France
Mont Saint-Michel	France
The Colosseum	Italy
The Leaning Tower of Pisa	Italy
The Trevi Fountain	Italy
The Uffizi Gallery	Italy
Big Ben	the United Kingdom|United Kingdom|England|UK|Britain
Stonehenge	the United Kingdom|United Kingdom|England|UK|Britain
The Statue of Liberty	the United States|United States|USA|US|America
The Golden Gate Bridge	the United States|United States|USA|US|America
Mount Rushmore	the United States|United States|USA|US|America
The Grand Canyon	the United States|United States|USA|US|America
The Taj Mahal	India
The Gateway of India	India
The Kremlin	Russia
Saint Basil's Cathedral	Russia
The Hermitage Museum	Russia
The Acropolis	Greece
The Parthenon	Greece
The Sagrada Familia	Spain
The Alhambra	Spain
The Prado Museum	Spain
The Brandenburg Gate	Germany
Neuschwanstein Castle	Germany
Christ the Redeemer	Brazil
Machu Picchu	Peru
Petra	Jordan
The Pyramids of Giza	Egypt
The Great Sphinx	Egypt
Angkor Wat	Cambodia
The Forbidden City	China
The Terracotta Army	China
The Potala Palace	China|Tibet
Mount Fuji	Japan
Kinkaku-ji	Japan
The Burj Khalifa	the United Arab Emirates|United Arab Emirates|UAE
The CN Tower	Canada
The Rijksmuseum	the Netherlands|Netherlands|Holland
The Atomium	Belgium
The Matterhorn	Switzerland
The Hagia Sophia	Turkey
The Blue Mosque	Turkey
The Western Wall	Israel
Chichen Itza	Mexico
Mount Kilimanjaro	Tanzania
Table Mountain	South Africa
Uluru	Australia
The Sydney Opera House	Australia
The Charles Bridge	the Czech Republic|Czech Republic|Czechia
Schonbrunn Palace	Austria
The Petronas Towers	Malaysia
Borobudur	Indonesia
The Shwedagon Pagoda	Myanmar|Burma
Gyeongbokgung Palace	South Korea|Korea
The Cliffs of Moher	Ireland
Edinburgh Castle	Scotland|the United Kingdom|United Kingdom|UK|Britain
"""

MOVIE_DIRECTOR = """
Jaws	Steven Spielberg
Jurassic Park	Steven Spielberg
Schindler's List	Steven Spielberg
The Godfather	Francis Ford Coppola
Apocalypse Now	Francis Ford Coppola
Pulp Fiction	Quentin Tarantino
Reservoir Dogs	Quentin Tarantino
Django Unchained	Quentin Tarantino
Inception	Christopher Nolan
The Dark Knight	Christopher Nolan
Interstellar	Christopher Nolan
Titanic	James Cameron
Avatar	James Cameron
The Terminator	James Cameron
Psycho	Alfred Hitchcock
Vertigo	Alfred Hitchcock
Rear Window	Alfred Hitchcock
2001: A Space Odyssey	Stanley Kubrick
A Clockwork Orange	Stanley Kubrick
Dr. Strangelove	Stanley Kubrick
Taxi Driver	Martin Scorsese
Goodfellas	Martin Scorsese
The Departed	Martin Scorsese
Star Wars	George Lucas
Alien	Ridley Scott
Blade Runner	Ridley Scott
Gladiator	Ridley Scott
Citizen Kane	Orson Welles
Lawrence of Arabia	David Lean
Seven Samurai	Akira Kurosawa
Rashomon	Akira Kurosawa
Spirited Away	Hayao Miyazaki
My Neighbor Totoro	Hayao Miyazaki
Fight Club	David Fincher
The Social Network	David Fincher
Forrest Gump	Robert Zemeckis
Back to the Future	Robert Zemeckis
Parasite	Bong Joon-ho|Bong Joon Ho
Oldboy	Park Chan-wook|Park Chan Wook
Pan's Labyrinth	Guillermo del Toro
The Shape of Water	Guillermo del Toro
Annie Hall	Woody Allen
Casablanca	Michael Curtiz
Gravity	Alfonso Cuaron
Mulholland Drive	David Lynch
Blue Velvet	David Lynch
Lost in Translation	Sofia Coppola
La La Land	Damien Chazelle
Whiplash	Damien Chazelle
Get Out	Jordan Peele
Moonlight	Barry Jenkins
The Grand Budapest Hotel	Wes Anderson
"""

PAINTING_ARTIST = """
the Mona Lisa	Leonardo da Vinci|Leonardo
The Last Supper	Leonardo da Vinci|Leonardo
The Starry Night	Vincent van Gogh|Van Gogh
Guernica	Pablo Picasso|Picasso
The Scream	Edvard Munch
The Persistence of Memory	Salvador Dali
The Birth of Venus	Sandro Botticelli|Botticelli
Girl with a Pearl Earring	Johannes Vermeer|Jan Vermeer|Vermeer
The Night Watch	Rembrandt
The Kiss	Gustav Klimt
American Gothic	Grant Wood
The Garden of Earthly Delights	Hieronymus Bosch
Las Meninas	Diego Velazquez|Velazquez
The Creation of Adam	Michelangelo
Impression, Sunrise	Claude Monet
The Great Wave off Kanagawa	Katsushika Hokusai|Hokusai
Nighthawks	Edward Hopper
The Son of Man	Rene Magritte
Liberty Leading the People	Eugene Delacroix
The Third of May 1808	Francisco Goya|Goya
Campbell's Soup Cans	Andy Warhol
The School of Athens	Raphael
Wanderer above the Sea of Fog	Caspar David Friedrich
A Sunday Afternoon on the Island of La Grande Jatte	Georges Seurat
The Arnolfini Portrait	Jan van Eyck
The Hay Wain	John Constable
"""

COMPANY_FOUNDER = """
Microsoft	Bill Gates|Paul Allen
Apple	Steve Jobs|Steve Wozniak
Amazon	Jeff Bezos
Facebook	Mark Zuckerberg
SpaceX	Elon Musk
Alibaba	Jack Ma
Oracle	Larry Ellison
Nike	Phil Knight|Bill Bowerman
Walmart	Sam Walton
Google	Larry Page|Sergey Brin
Netflix	Reed Hastings|Marc Randolph
Twitter	Jack Dorsey
LinkedIn	Reid Hoffman
eBay	Pierre Omidyar
Virgin Group	Richard Branson
Huawei	Ren Zhengfei
IKEA	Ingvar Kamprad
Zara	Amancio Ortega
Spotify	Daniel Ek
Nvidia	Jensen Huang
Intel	Robert Noyce|Gordon Moore
Instagram	Kevin Systrom
WhatsApp	Jan Koum|Brian Acton
Wikipedia	Jimmy Wales|Larry Sanger
SoftBank	Masayoshi Son
Samsung	Lee Byung-chul
"""


def builtin_relations() -> list[Relation]:
    return [
        _rel("country_capital", ["The capital of {} is", "{}'s capital city is", "The capital city of {} is called"], COUNTRY_CAPITAL),
        _rel("us_state_capital", ["The capital of the U.S. state of {} is", "The state capital of {} is", "In the United States, the capital of {} is"], US_STATE_CAPITAL),
        _rel("element_symbol", ["The chemical symbol for {} is", "In the periodic table, the symbol of {} is", "The element {} has the chemical symbol"], ELEMENT_SYMBOL),
        _rel("book_author", ["The book {} was written by", "{} is a book by the author", "The author of {} is"], BOOK_AUTHOR),
        _rel("landmark_country", ["{} is located in the country of", "{} can be found in the country of", "To visit {}, you have to travel to the country of"], LANDMARK_COUNTRY),
        _rel("movie_director", ["The film {} was directed by", "{} is a film directed by", "The director of the movie {} is"], MOVIE_DIRECTOR),
        _rel("painting_artist", ["The painting {} was painted by", "{} is a famous painting by", "The artist who painted {} is"], PAINTING_ARTIST),
        _rel("company_founder", ["The company {} was founded by", "{} is a company founded by", "The founder of {} is"], COMPANY_FOUNDER),
    ]


def load_relation_json(path: str | Path, min_answer_diversity: float = 0.2, min_answers: int = 20) -> Relation:
    """Load a relation file in the LRE layout (Hernandez et al. 2023, github.com/evandez/relations):
    {"name": ..., "prompt_templates": [...], "prompt_templates_zs": [...], "samples": [{"subject", "object"}]}.

    Template 0 is the first few-shot-style template; zero-shot templates are appended (deduped).
    A relation is swap-eligible only if it has >= `min_answers` distinct answers and
    distinct/total >= `min_answer_diversity`, so recall can't be passed by guessing a common label.
    """
    d = json.loads(Path(path).read_text())
    templates = []
    for t in d["prompt_templates"] + d.get("prompt_templates_zs", []):
        if t.count("{}") == 1 and t not in templates:
            templates.append(t)
    r = Relation("lre_" + Path(path).stem, templates)
    seen = set()
    for s in d["samples"]:
        if s["subject"] in seen:
            continue
        seen.add(s["subject"])
        obj = s["object"]
        r.facts.append(Fact(r.name, s["subject"], obj if isinstance(obj, list) else [obj]))
    n_ans = len({f.answers[0].lower() for f in r.facts})
    r.swap_eligible = n_ans >= min_answers and n_ans / max(1, len(r.facts)) >= min_answer_diversity
    return r
