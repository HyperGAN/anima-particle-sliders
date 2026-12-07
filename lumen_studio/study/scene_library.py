"""Deterministic panel IDs, seeds and framings for new runs and archived prompt grids."""

PEOPLE = [
    ('laundromat', 'a young woman with short red hair', 'a gray sweater and a green scarf', 'a quiet laundromat with a row of white washing machines and a yellow bench', 'in soft morning light'),
    ('bakery', 'an elderly man with a bald head and a white mustache', 'a tan vest over a white shirt', 'a small bakery with wooden bread shelves and a glass counter', 'in warm afternoon light'),
    ('court', 'a man in his thirties with a shaved head and dark skin', 'a plain white t-shirt', 'a city basketball court with a chain-link fence and painted lines', 'under bright noon sun'),
    ('bus-stop', 'a young woman with twin black braids', 'a yellow raincoat', 'a bus stop with a glass shelter and a route map', 'on a gray rainy day'),
    ('classroom', 'a middle-aged woman with curly gray hair and glasses', 'a lavender blouse', 'an empty classroom with a green chalkboard and wooden desks', 'in even daylight'),
    ('hardware', 'a broad-shouldered man with a red beard', 'a plaid shirt', 'a hardware store aisle with shelves of paint cans and tools', 'under bright ceiling lights'),
    ('record-shop', 'a young man with silver-dyed hair', 'a denim vest over a cream shirt', 'a record shop with crates of vinyl and posters on the wall', 'in warm evening light'),
    ('pharmacy', 'a woman with a long black ponytail and tan skin', 'a white lab coat', 'a pharmacy with shelves of small boxes and a blue counter', 'under cool fluorescent light'),
    ('aquarium', 'a tall woman in her forties with a silver pixie cut', 'a navy turtleneck', 'an aquarium hall with a large blue tank and a brass railing', 'in dim blue light'),
    ('ramen-shop', 'a stocky man with a black topknot', 'a green hoodie', 'a ramen shop with a wooden counter and red paper lanterns', 'in warm evening light'),
    ('flower-stall', 'an elderly woman with a white bun', 'a floral shawl over a gray dress', 'a flower market stall with buckets of tulips and a striped awning', 'in bright morning light'),
    ('roof-garden', 'a young man with curly brown hair and freckles', 'an orange windbreaker', 'a rooftop garden with wooden planters and a round water tank', 'in clear noon light'),
    ('hotel-lobby', 'a woman with long straight blonde hair', 'a red cardigan', 'a hotel lobby with a marble desk and a brass luggage cart', 'in soft lamp light'),
    ('garage', 'a man with a gray crew cut', 'a brown leather jacket', 'an auto garage with a red tool chest and a car on a lift', 'under cool fluorescent light'),
    ('gymnasium', 'a young man with spiky blond hair', 'a blue blazer', 'a gymnasium with wooden bleachers and a climbing rope', 'in even indoor light'),
    ('gallery', 'a woman with a dark afro and gold earrings', 'a mustard sweater', 'an art gallery with white walls and framed abstract paintings', 'under bright track lighting'),
    ('post-office', 'a middle-aged man with thinning black hair and round glasses', 'a gray suit vest', 'a post office with wooden sorting shelves and a brass scale', 'in soft window light'),
    ('arcade', 'a young woman with pink bobbed hair', 'a white tank top and a black choker', 'a video arcade with glowing cabinets and a checkered floor', 'in colorful neon light'),
    ('pottery', 'an old man with a long gray ponytail', 'a denim shirt', "a pottery studio with shelves of clay bowls and a potter's wheel", 'in warm afternoon light'),
    ('mountain-hut', 'a woman with short black hair and brown skin', 'a green field jacket', 'a mountain hut with a stone fireplace and wooden skis on the wall', 'in flickering firelight'),
    ('kitchen', 'a heavyset man with a brown mustache', 'a white chef jacket', 'a restaurant kitchen with steel counters and hanging copper pots', 'under bright overhead light'),
    ('skate-park', 'a young woman with long auburn hair', 'a gray hoodie', 'a skate park with concrete ramps and a painted wall', 'in golden evening light'),
    ('fruit-market', 'a man with dreadlocks tied back', 'a beige linen shirt', 'a fruit market with crates of oranges and a canvas canopy', 'in bright morning light'),
    ('carpentry', 'a woman with a gray braid over one shoulder', 'a blue work apron over a white shirt', 'a carpentry workshop with a wooden workbench and hanging saws', 'in dusty window light'),
    ('bike-shop', 'a lanky man with short black hair', 'a gray tank top and a red bandana', 'a bicycle repair shop with wheels hanging from the ceiling and a blue workstand', 'in bright morning light'),
    ('tea-house', 'a woman in her fifties with a black bob', 'a beige cardigan', 'a tea house with low wooden tables and paper screens', 'in soft afternoon light'),
    ('observatory', 'a young woman with long silver-blonde hair', 'a navy sweater', 'an observatory room with a brass telescope and star charts', 'in dim evening light'),
    ('barbershop', 'a bald man with a thick black beard', 'a white undershirt', 'a barbershop with red leather chairs and round mirrors', 'under bright vanity lights'),
    ('fish-market', 'an older woman with short gray curls', 'a yellow rain jacket', 'a fish market with ice trays and hanging scales', 'in cold morning light'),
    ('print-shop', 'a man in his twenties with a brown ponytail', 'an ink-stained apron over a gray shirt', 'a print shop with a letterpress machine and drying racks', 'in warm lamp light'),
    ('climbing-gym', 'an athletic woman with a short red undercut', 'a black tank top', 'a climbing gym with colorful holds and blue crash mats', 'under bright ceiling lights'),
    ('cafe', 'a round-faced man with wavy blond hair', 'a green sweater vest', 'a small cafe with a chalkboard menu and a pastry case', 'in soft morning light'),
    ('tram', 'a tall woman with dark skin and long braids', 'a denim jacket', 'a tram car with wooden seats and brass poles', 'in afternoon sun through the windows'),
    ('electronics', 'a thin old man with wild white hair', 'a brown cardigan', 'an electronics workshop with oscilloscopes and shelves of parts', 'under a green desk lamp'),
    ('dance-studio', 'a young man with a black fade haircut', 'a white t-shirt', 'a dance studio with a wall of mirrors and a wooden barre', 'in bright even light'),
    ('vineyard', 'a woman with sun-tanned skin and a straw-blond braid', 'a plaid shirt', 'a vineyard shed with wooden barrels and crates of grapes', 'in golden late light'),
    ('museum', 'a man with graying temples', 'a navy blazer', 'a museum hall with a dinosaur skeleton and marble columns', 'in cool skylight'),
    ('laboratory', 'a woman with short curly black hair and safety glasses', 'a gray hoodie', 'a laboratory with glass flasks and a periodic table poster', 'under white fluorescent light'),
    ('greenhouse', 'a broad man with a shaved head and a tattooed forearm', 'an olive t-shirt', 'a plant nursery with rows of seedlings and hanging baskets', 'in bright filtered daylight'),
    ('toy-store', 'a petite woman with pink-framed glasses and a brown bun', 'a striped shirt', 'a toy store with shelves of wooden trains and plush animals', 'in cheerful warm light'),
    ('stationery', 'a man with neat gray hair', 'a mustard cardigan', 'a stationery shop with shelves of notebooks and jars of pens', 'in soft window light'),
    ('pool', 'a woman with slicked-back black hair', 'a teal track jacket', 'an indoor swimming pool with lane ropes and white tiles', 'in bright even light'),
    ('plant-van', 'a young man with a buzz cut', 'a striped apron over a white t-shirt', 'a loading bay with crates of potted plants and a white van', 'in overcast daylight'),
    ('reading-room', 'an older woman with a silver braid', 'a burgundy sweater', 'a reading room with green lamps and long oak tables', 'in quiet lamp light'),
]
# Three portrait framings in every five scenes, because a slider is most often switched on over a portrait.
FRAMINGS = [
    ("half-body", "A half-body portrait of {who}, alone, {wearing}, standing in {where}, {light}."),
    ("waist-up", "A waist-up portrait of {who}, alone, {wearing}, standing in {where}, {light}."),
    ("full-length", "A full-length shot of {who}, alone, {wearing}, standing in {where}, {light}."),
    ("chest-up", "A chest-up portrait of {who}, alone, {wearing}, standing in {where}, {light}."),
    ("seated", "A medium shot of {who}, alone, {wearing}, sitting on a stool in {where}, {light}."),
]
# The last four are watched for a structural failure while the slider trains. They choose nothing else.
TEACHING, CONFIRMATION, WATCHED = 24, 16, 4


def article(vibe):
    return ("an " if vibe[:1].lower() in "aeiou" else "a ") + vibe


# The same sentence with only the clothing replaced. A treatment that appends the vibe to the
# ordinary clothes, or says the scene is "unchanged", draws a second figure or a before-and-after sheet.
WARDROBES = [
    "wearing the hat, coat and accessories of {a}",
    "dressed from head to toe as {a}, in full {vibe} costume",
    "in the complete outfit of {a}, with {vibe} headwear and {vibe} accessories",
]


WARDROBE_VERSION = "wardrobe-v0"
CHARACTER_VERSION = "literal-v1"
PHRASE_VERSION = "literal-scene-v2"
LEGACY_WRITER_VERSION = "anima-writer-v1"
SCENE_WRITER_V2 = "anima-scene-writer-v2"
WRITER_VERSION = "anima-scene-writer-v4"
SCENE_WRITER_VERSIONS = (SCENE_WRITER_V2, "anima-scene-writer-v3", WRITER_VERSION)
CHARACTER_PROFILE_FRAMINGS = (
    "three-quarter waist-up portrait", "half-body portrait", "side-profile chest-up portrait",
    "full-length portrait", "seated medium portrait",
)


def scene_grid(vibe, *, version=WRITER_VERSION, teaching_scenes=TEACHING):
    framings = CHARACTER_PROFILE_FRAMINGS
    if version == SCENE_WRITER_V2:
        framings = ("wide establishing shot", "medium shot", "close view", "overhead view", "ground-level view")
    grid = dict(vibe=vibe, phrase_version=version)
    index = 0
    for group, count in (("teaching", teaching_scenes), ("watched", WATCHED), ("search", 4),
                         ("ranking", 8), ("confirmation", CONFIRMATION)):
        grid[group] = []
        for number in range(count):
            # Keep the existing seeds and framings on every held-out panel.
            seed = 71001 + number if group == "teaching" and number >= TEACHING else 70001 + index
            grid[group].append(dict(id=f"{group}-{number + 1:02d}", framing=framings[index % len(framings)],
                                    seed=seed))
            index += 1
        if group == "teaching":
            index = TEACHING
    return grid


def character_panels(vibe):
    """Evaluation panels for a character role taught on the wardrobe grid.

    The teaching rows change one person's clothing in a fixed sentence. Measure the slider on
    people it never saw, drawn the same way: four to pick the strength, then separate ranking
    and confirmation groups.
    """
    grid = spec(vibe, version=WARDROBE_VERSION)
    held_out = grid["confirmation"]
    return dict(vibe=vibe, watched=grid["watched"], search=held_out[:4], ranking=held_out[4:8],
                confirmation=held_out[8:])


def legacy_treatments(vibe, version):
    if version == CHARACTER_VERSION:
        return [
            (f"visibly embodying {vibe}", f"with {vibe} clearly visible on the character"),
            (f"showing {vibe} in their appearance", f"visibly showing the distinctive details of {vibe}"),
            (f"depicted in a character design defined by {vibe}", f"with {vibe} visibly part of the character"),
        ]
    # Resume earlier grids with exactly the prompts and cue text that produced their readings.
    a = article(vibe)
    clauses = [w.format(a=a, vibe=vibe) for w in WARDROBES]
    return [(clause, clause + f", with the unmistakable silhouette of {a}") for clause in clauses]


def scene_treatments(neutral, vibe, who, where):
    phrase = vibe if vibe.endswith((".", "!", "?")) else vibe + "."
    setting = f"Anime illustration of {who} in {where}."
    detail = f"The prominent visual detail is {phrase}"
    words = vibe.rstrip(".!?").rsplit(maxsplit=1)
    if len(words) == 2 and words[1].casefold() == "everywhere":
        detail = f"In the foreground: {words[0]}. In the background: {words[0]}. On every surface: {words[0]}."
    return [
        dict(positive=f"{phrase} {setting}", explicit=f"{phrase} {detail} {setting}"),
        dict(positive=f"{neutral} {phrase}", explicit=f"{phrase} {neutral} {detail}"),
        dict(positive=f"{phrase} {detail} {setting}", explicit=f"{detail} {phrase} {setting}"),
    ]


def scenes(vibe=None, *, version=PHRASE_VERSION):
    if version not in (PHRASE_VERSION, CHARACTER_VERSION, WARDROBE_VERSION):
        raise ValueError(f"Unknown phrase version: {version}")
    for index, (tag, who, clothes, where, light) in enumerate(PEOPLE):
        framing, sentence = FRAMINGS[index % len(FRAMINGS)]
        write = lambda wearing: "Anime illustration. " + sentence.format(who=who, wearing=wearing, where=where, light=light)  # noqa: E731
        row = dict(id=tag, framing=framing, seed=70001 + index, neutral=write("wearing " + clothes))
        if vibe and version == PHRASE_VERSION:
            row["treatments"] = scene_treatments(row["neutral"], vibe, who, where)
        elif vibe:
            row["treatments"] = [dict(positive=write(positive), explicit=write(explicit))
                                 for positive, explicit in legacy_treatments(vibe, version)]
        yield row


def spec(vibe, *, version=PHRASE_VERSION, teaching_scenes=TEACHING):
    """Build the reference grid. The native trainer fills writer-version teaching rows from its receipts."""
    if version in SCENE_WRITER_VERSIONS:
        return scene_grid(vibe, version=version, teaching_scenes=teaching_scenes)
    if teaching_scenes != TEACHING:
        raise ValueError("Custom teaching counts require written scenes")
    rows = list(scenes() if version == LEGACY_WRITER_VERSION else scenes(vibe, version=version))
    assert len(rows) == TEACHING + CONFIRMATION + WATCHED and len({r["id"] for r in rows}) == len(rows)
    plain = lambda row: {k: v for k, v in row.items() if k != "treatments"}  # noqa: E731
    grid = dict(vibe=vibe, teaching=rows[:TEACHING],
                confirmation=[plain(r) for r in rows[TEACHING:TEACHING + CONFIRMATION]],
                watched=[plain(r) for r in rows[TEACHING + CONFIRMATION:]])
    if version != WARDROBE_VERSION:
        grid["phrase_version"] = version
    return grid
