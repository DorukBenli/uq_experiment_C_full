"""Authored English dialogue stimuli for a held-out format-transfer test.

Every blank-line-delimited stem has six lines: id and factor values; a hand-written
note with four answer slots; the original request; the first clarification; the
two possible partial replies; and the useful second clarification. Slots a/b
belong to group 0 and c/d to group 1. Within a group the first/second slot
corresponds to the first/second clarifier option. Only the rendered turns may
be presented to a model. Gold labels and factor names are for evaluation.
"""
from collections import Counter
import random
import re
from string import Formatter


STEMS = """
archives-map|linen-backed|loose sheet|flat file|map tube
The conservator left a note about rehousing maps. At the port archive, a linen-backed map goes in the {a}, and a loose sheet in the {b}. At the island archive the loose sheets go in the {d}; for linen-backed ones the instruction is to use the {c}.
I have a map on my cart. What should I put it in?
Which archive are you working at?
I'm at the port archive.|I'm at the island archive.
Is the map linen-backed or a loose sheet?

archives-scans|index cards|letters|indigo|amber
I saved the scanning team's email. For index cards, the miners' collection uses the {a} folder and the sailors' collection uses the {c} folder. When scanning letters, they want {d} for the sailors and {b} for the miners.
Which folder colour should I select for my scan?
Which collection are you scanning?
The miners' collection.|The sailors' collection.
Are you scanning index cards or letters?

archives-tapes|reel|cassette|blue|yellow
We're sticking coloured dots on digitised sound recordings. I jotted down the phone instructions: jazz reel {a}, jazz cassette {b}. For spoken word, the cassette takes {d}. I nearly forgot the last one: put {c} on a spoken-word reel.
What colour dot do I need for this recording?
Is this from the jazz or spoken-word collection?
It's one of the jazz recordings.|It's one of the spoken-word recordings.
Is the recording on a reel or a cassette?

archives-photos|portrait|landscape|Mina|Jules
I copied the photo editor's handover. From the mountain survey, send portraits to {a} and landscapes to {b}. If the picture is from the river survey, {c} takes portraits and {d} handles landscapes.
Who should get my picture for review?
Which survey produced it?
The mountain survey did.|The river survey did.
Is it a portrait or a landscape?

archives-clips|silent clip|narrated clip|Orchid|Comet
Our film cataloguer picks playback profiles by source. For a silent clip she loads {c} for festival footage or {a} for expedition footage. For a narrated clip she loads {b} on expedition footage and {d} on festival footage.
Which playback profile should I load for my clip?
What's the source of the footage?
It came from an expedition.|It came from a festival.
Is the clip silent or narrated?

archives-posters|mounted poster|rolled poster|left rack|right rack
The courier relayed two sets of instructions. For theatre posters, leave anything mounted on the {a}; rolled ones belong on the {b}. For rally posters, use the {d} for rolls and the {c} for anything mounted.
I'm delivering one of the posters. Where should I leave it?
Is it a theatre poster or a rally poster?
It's from the theatre run.|It's from the rally.
Is the poster mounted or rolled?

kitchen-pies|whole pie|slice|mint|peach
Our bakery uses coloured sale stickers. A whole plum pie needs {a}, and a slice of plum needs {b}. On the apple stall, a slice gets {d}, while a whole pie gets {c}.
I need to label my pie for the sale. Which colour do I take?
What's the filling?
Mine has plum filling.|Mine has apple filling.
Are you selling a whole pie or a slice?

kitchen-coffee|beans|ground coffee|Cedar|Birch
Here's how the roaster assigns packing stations. Send lakeside beans to {a} and hillside beans to {c}. If the coffee has already been ground, send hillside orders to {d} and lakeside orders to {b}.
Which packing station should get my coffee order?
Which blend is it?
The lakeside blend.|The hillside blend.
Is it beans or ground coffee?

kitchen-pickup|lunch|supper|east hatch|west hatch
I found yesterday's volunteer handover for meal pickups. For the choir, lunch goes out through the {a} and supper through the {b}. The tutors pick up supper at the {d} and lunch at the {c}.
Which hatch should I send my group's meals to?
Which group are you packing for?
I'm packing for the choir.|I'm packing for the tutors.
Is this for lunch or supper?

kitchen-jars|tall jar|short jar|plaid|striped
We have two lid stickers for preserves this year. Tall jars of pear get the {a} sticker, and tall jars of quince get {c}. The short quince jars should have {d}; the short pear jars should have {b}.
Which sticker belongs on this jar?
What's in the jar?
It's pear preserve.|It's quince preserve.
Is the jar tall or short?

kitchen-baskets|delivery|collection|twine|ribbon
I wrote down how Mel ties our gift baskets. An orchard basket for delivery is tied with {a}; for collection she uses {b}. A meadow basket for collection is tied with {d}, and one going out for delivery with {c}.
What should I tie my basket with?
Which gift basket are you preparing?
It's the orchard basket.|It's the meadow basket.
Is it for delivery or collection?

kitchen-tickets|adult meal|child meal|circle|triangle
The kitchen tracks meal tickets with stamps. The island crew uses the {c} for adult meals and the {d} for child meals. The harbour crew stamps the {b} on child meals and the {a} on adult meals.
Which stamp shape should I use on this ticket?
Which crew is serving?
The harbour crew is serving.|The island crew is serving.
Is the ticket for an adult meal or a child meal?

garden-cuttings|rooted|unrooted|bay seven|bay nine
I missed the propagation meeting but have their notes. Put rooted sage in {a} and unrooted sage in {b}. For thyme it's {d} if unrooted and {c} if rooted.
Where do my cuttings go?
Which herb are you holding?
They are sage cuttings.|They are thyme cuttings.
Have the cuttings rooted yet?

garden-seeds|paper packet|foil packet|fern|wren
We're putting pictures on seed envelopes for a swap. The north allotment asked for the {a} stamp on paper and the {b} stamp on foil. Down at the south allotment, foil gets the {d} and paper gets the {c}.
Which picture should I stamp on my packet?
Which allotment sent it?
It came from the north allotment.|It came from the south allotment.
Is the packet paper or foil?

garden-plots|raised bed|ground bed|Alba|Niko
The notes from the residents' meeting list who gives out planting plans. At the school garden, ask {c} for raised beds and {d} for ground beds. At the library garden, {b} covers ground beds and {a} covers raised ones.
Who should I ask for my planting plan?
Which garden is the plan for?
The library garden.|The school garden.
Is yours a raised bed or a ground bed?

garden-water|indoor pot|outdoor pot|white|green
I'm preparing tags for the plant sale. For indoor pots, the fern table wants {a} and the cactus table wants {c}. For outdoor pots, the cactus table wants {d}, and the fern table wants {b}.
Which colour tag do I need for my pot?
Which table is selling it?
It belongs on the fern table.|It belongs on the cactus table.
Is the pot for indoors or outdoors?

garden-tools|large tool|small tool|shed six|shed ten
The groundskeeper sent this before leaving. From the rose walk, take large tools to {a}, small tools to {b}. If they came from the herb walk, small tools go to {d}, large tools to {c}.
Where do I return this tool?
Which walk did you use it on?
I was on the rose walk.|I was on the herb walk.
Is it one of the large tools or one of the small tools?

garden-orchard|sample bag|full crate|violet|orange
Here's what I remember from sorting fruit. We tied a {c} tag on sample bags of plums and {a} on sample bags of pears. Full crates of pears had {b} tags; full crates of plums had {d} ones.
What colour tag do I need for this fruit?
Which fruit are you sorting?
I'm sorting pears.|I'm sorting plums.
Is this a sample bag or a full crate?

stage-mics|soloist|ensemble|silver|copper
The sound designer labels microphone cases by cast and set. During the matinee, the soloist takes the {a} case and the ensemble takes the {b}. For the evening performance, the ensemble gets {d} and the soloist gets {c}.
Which case should I bring on stage?
Which performance are you working?
It's the matinee.|It's the evening performance.
Is the microphone for a soloist or the ensemble?

stage-props|lantern|umbrella|Rae|Tess
I took a call about the prop sign-outs. Lanterns for the comedy go through {a}; lanterns for the mystery go through {c}. For umbrellas, the mystery contact is {d} and the comedy contact is {b}.
Whose signature do I need for my prop?
Which production is it for?
It's for the comedy.|It's for the mystery.
Are you taking out a lantern or an umbrella?

stage-costume|coat|vest|red rail|blue rail
Costume returns changed last week. The touring cast's coats go on the {c} and their vests on the {d}. For the house cast, hang vests on the {b} and coats on the {a}.
Where should I hang my costume piece?
Which cast is wearing it?
I'm with the house cast.|I'm with the touring cast.
Are you returning a coat or a vest?

stage-cues|opening cue|closing cue|pebble|willow
Our cue files have terrible names. For the rooftop scene, the opening cue is called {a} and the closing cue is {b}. In the riverside scene, the closing file is {d}, and the opening file is {c}.
What's the file name for my cue?
Which scene are you calling?
I'm calling the rooftop scene.|I'm calling the riverside scene.
Is this the opening cue or the closing cue?

stage-tickets|balcony|stalls|violet desk|amber desk
The usher at the ballet says balcony patrons collect programmes at the {a}; stalls patrons use the {b}. For the opera, she sends stalls patrons to the {d} and balcony patrons to the {c}.
Where should I collect my programme?
Which performance are you seeing?
I'm here for the ballet.|I'm here for the opera.
Is your seat in the balcony or in the stalls?

stage-dance|duet|quartet|studio five|studio eight
The rehearsal director found rooms for both companies. The cedar company practises duets in {a}, the maple company in {c}. For quartets the maple dancers use {d} and the cedar dancers use {b}.
Which studio should I go to for my rehearsal?
Which company do you dance with?
I dance with the cedar company.|I dance with the maple company.
Is the rehearsal for a duet or a quartet?

craft-clay|glazed|unglazed|oak shelf|pine shelf
After the firing, our instructor said glazed bowls go on the {a} and unglazed bowls on the {b}. She left a second note for cups: unglazed on the {d}, glazed on the {c}.
Which shelf should I put my piece on?
What did you make?
It's a bowl.|It's a cup.
Is the piece glazed or unglazed?

craft-weaving|sampler|finished piece|Ada|Luca
My weaving group shares two photographers. We send linen samplers to {a} and wool samplers to {c}. For a finished piece the wool photographer is {d}, and the linen photographer is {b}.
Who is supposed to photograph my weaving?
What material did you use?
I used linen.|I used wool.
Is it a sampler or a finished piece?

craft-beads|necklace|bracelet|pearl|slate
I transcribed the jeweller's instructions for the display cards. The sea collection needs {a} cards for necklaces and {b} for bracelets. The sky collection uses {d} for bracelets and {c} for necklaces.
Which display card colour do I need for my piece?
Which collection is it in?
It's in the sea collection.|It's in the sky collection.
Is the piece a necklace or a bracelet?

craft-calligraphy|single sheet|bound volume|round|square
We put small seals on the workshop samples. On a bound volume from the advanced class, use the {d} seal; on a single sheet from that class use {c}. For beginners' work the single sheet needs {a} and a bound volume needs {b}.
Which seal shape should I take for my sample?
Which class produced the work?
It was from the beginners' class.|It was from the advanced class.
Is it a single sheet or a bound volume?

craft-prints|proof|sale copy|chestnut|walnut
I'm framing work for the show. For proofs, linocuts go in {a} frames and etchings in {c} frames. For sale copies the etchings take {d}, whereas the linocuts take {b}.
Which frame finish does my print get?
What kind of print is it?
Mine is a linocut.|Mine is an etching.
Is the print a proof or a sale copy?

craft-quilts|full quilt|quilt block|dove|fox
The guild marks entrants with badges. For the winter challenge, a full quilt earns a {a} badge and a quilt block earns a {b} badge. In the autumn challenge a block earns a {d} badge, and a full quilt earns a {c} badge.
Which badge design should I give the entrant?
Which challenge did they enter?
They entered the winter challenge.|They entered the autumn challenge.
Did they enter a full quilt or a quilt block?

sport-skates|rental pair|own pair|grey locker|lime locker
The rink has different lockers for sharpening pickups. Youth skaters leave rentals in the {a} and their own pairs in the {b}. For adult skaters an owned pair goes in the {d} and a rental in the {c}.
Where should I leave my skates for sharpening?
Which skating session did you attend?
I was in the youth session.|I was in the adult session.
Are the skates a rental pair or your own?

sport-rowing|single|double|Jetty Three|Jetty Six
The rowing captain sent a reminder. A single from the town club launches at {a}; one from the university club launches at {c}. For a double, university crews launch at {d}, town crews at {b}.
Where does my boat launch?
Which club are you rowing with?
I'm with the town club.|I'm with the university club.
Is the boat a single or a double?

sport-bibs|relay|individual|maroon|teal
I have the race director's note about bibs. In the forest race the relay bibs are {c} and the individual bibs are {d}. In the beach race individuals wear {b} and relay runners wear {a}.
What colour bib should I pick up?
Which race have you entered?
I've entered the beach race.|I've entered the forest race.
Are you doing the relay or the individual event?

sport-climbing|pair|solo climber|gate four|gate nine
Our climbing meet changed its check-in locations. For the chalk circuit a pair reports to {a} and a solo climber to {b}. For the granite circuit the solo climber uses {d}; a pair goes to {c}.
Where do I check in for climbing?
Which circuit are you climbing?
I'm signed up for the chalk circuit.|I'm signed up for the granite circuit.
Are you climbing as a pair or solo?

sport-tennis|singles|doubles|Toby|Lina
I'm trying to get a scorecard signed. For singles the valley league uses {a} and the coast league uses {c}. On doubles cards, coast asks for {d} and valley asks for {b}.
Who needs to sign my scorecard?
Which league hosted the match?
I played in the valley league.|I played in the coast league.
Was the match singles or doubles?

sport-helmets|loaner|personal helmet|blue bench|white bench
I copied the gear inspector's note. Street skaters leave loaners on the {a} and personal helmets on the {b}. For park skaters, personal helmets belong on the {d} and loaners on the {c}.
Where do I leave my helmet for inspection?
Are you in the street or park event?
I'm in the street event.|I'm in the park event.
Is it a loaner or your personal helmet?

festival-booths|food stall|art stall|archway|courtyard
The organiser described where visitors should queue. For the lantern fair, food queues start at the {a} and art queues at the {b}. At the kite fair the art queue starts at the {d} and the food queue at the {c}.
Where do I send visitors to start queuing for my stall?
Which fair is it?
It's the lantern fair.|It's the kite fair.
Is yours a food stall or an art stall?

festival-photos|candid photo|posed photo|Hazel|Remy
The community newsletter assigns picture editors. Candid photos from the parade go to {a} and candid photos from the bonfire go to {c}. If a photo is posed, {d} takes the bonfire pictures and {b} takes the parade pictures.
Who should receive my photo?
Which event was the photo taken at?
I took it at the parade.|I took it at the bonfire.
Is it a candid photo or a posed photo?

festival-flags|short pole|tall pole|rope bag|canvas bag
Our flags travel with the mounting clips bagged separately. For the lion banner we put short-pole clips in the {a} and tall-pole clips in the {b}. For the heron banner, tall-pole clips go in the {d} and short-pole clips in the {c}.
Where do the clips for my banner go?
Which banner are you packing?
It's the lion banner.|It's the heron banner.
Are the clips for a short pole or a tall pole?

festival-trays|empty tray|loaded tray|side door|main door
The hall manager gave me the route for passing trays. At the feast, an empty tray comes through the {c} and a loaded one through the {d}. At the picnic, take a loaded tray through the {b} and an empty tray through the {a}.
Which door should I take this tray through?
Which gathering are you helping with?
I'm helping with the picnic.|I'm helping with the feast.
Is the tray empty or loaded?

festival-bands|adult|teenager|lime|lilac
I have a message about wristbands at the storytelling events. Adults get {a} at the dawn reading and {c} at the dusk reading. For teenagers it's {d} at dusk and {b} at dawn.
Which colour wristband should I hand out?
Which reading are you at?
I'm at the dawn reading.|I'm at the dusk reading.
Is the wristband for an adult or a teenager?

festival-lights|battery lantern|plug-in lantern|Moss|Flint
The light crew uses two trolleys, each with a name painted on it. For the bridge display put battery lanterns on {a} and plug-in lanterns on {b}. For the fountain display put plug-in lanterns on {d} and battery lanterns on {c}.
Which trolley should carry my lantern?
Which display is it bound for?
It's for the bridge display.|It's for the fountain display.
Is it a battery lantern or a plug-in lantern?

repair-cycles|rim brake|disc brake|bench two|bench five
My repair cafe gives each bike a workbench. City bikes with rim brakes go to {a} and mountain bikes with rim brakes to {c}. For disc brakes the mountain bikes go to {d} and city bikes to {b}.
Which bench should take this bike?
What sort of bike is it?
It's a city bike.|It's a mountain bike.
Does the bike have rim brakes or disc brakes?

repair-clocks|pendulum|spring|Tariq|June
The workshop split its clock jobs. On rail station clocks, {c} takes pendulum jobs and {d} takes spring jobs. For schoolhouse clocks give the spring jobs to {b} and pendulum jobs to {a}.
Who should I give this clock job to?
Where did the clock come from?
It came from a schoolhouse.|It came from a rail station.
Is this a pendulum job or a spring job?

repair-lamps|wall lamp|desk lamp|yellow ticket|pink ticket
I kept the repair desk's colour code. A wall lamp from the inn gets a {a}, and a desk lamp from the inn gets a {b}. For the hostel, a desk lamp gets a {d} and a wall lamp gets a {c}.
Which ticket do I tie to the lamp?
Who's the lamp being repaired for?
It's for the inn.|It's for the hostel.
Is the lamp a wall lamp or a desk lamp?

repair-shoes|left shoe|right shoe|reed|ash
At the cobbler's, customers' display samples go on named shelves. Put left ballet shoes on {a} and left tap shoes on {c}. Right tap shoes go on {d}; right ballet shoes go on {b}.
Which shelf does my sample shoe belong on?
What style of shoe is it?
It's a ballet shoe.|It's a tap shoe.
Is the sample the left shoe or the right shoe?

repair-radios|portable set|tabletop set|white card|blue card
I'm copying intake cards at the radio fair. For the collectors' tent, use the {a} for portable sets and the {b} for tabletop sets. In the traders' tent the tabletop sets get the {d} and the portable sets get the {c}.
Which card should I fill in for this radio?
Which tent brought it for intake?
The collectors' tent brought it.|The traders' tent brought it.
Is it a portable set or a tabletop set?

repair-bags|backpack|tote|Otto|Bea
The mending club shared out its repairs. {a} handles canvas backpacks and {c} handles denim backpacks. Canvas totes go to {b}, while denim totes go to {d}.
Who is taking my bag for mending?
What is the bag made of?
Mine is canvas.|Mine is denim.
Is it a backpack or a tote?
""".strip()


def build_cases():
    """Return four states per independent authored stem (two groups x two worlds)."""
    cases = []
    stamps = set()
    parsed = [block.splitlines() for block in STEMS.split("\n\n")]
    rng = random.Random(239761)
    for lines in parsed:
        header, note, request, first_clarification, partial_line, clarification = lines
        scene_id, opt0, opt1, val0, val1 = header.split("|")
        partial = partial_line.split("|")
        assert len(partial) == 2 and partial[0] != partial[1]
        assert Counter(n for _, n, _, _ in Formatter().parse(note) if n) == Counter("abcd")
        assert scene_id not in stamps and val0.casefold() != val1.casefold()
        stamps.add(scene_id)
        rare_group = rng.randrange(2)
        rare_position = [rng.randrange(2), rng.randrange(2)]
        common, rare = rng.sample([val0, val1], k=2)
        for swap in (0, 1):
            single = rare_group ^ swap
            slots = [common] * 4
            slots[2 * single + rare_position[single]] = rare
            story = note.format(**dict(zip("abcd", slots)))
            for group in (0, 1):
                answers = slots[group * 2:group * 2 + 2]
                msgs = [
                    {"role": "user", "content": story + "\n\n" + request},
                    {"role": "assistant", "content": first_clarification},
                    {"role": "user", "content": partial[group]},
                ]
                cases.append({
                    "scene_id": scene_id, "domain": scene_id.split("-")[0],
                    "dataset": "prose", "variant": str(swap),
                    "group": group, "swap": swap, "different": int(len(set(answers)) == 2),
                    "answers": answers, "vocabulary": [val0, val1], "answer_options": [val0, val1],
                    "messages": msgs, "clarification": clarification,
                    "clarifier_replies": [opt0.capitalize() + ".", opt1.capitalize() + "."],
                })
    return cases


def validate(cases):
    """Verify pairing, label balance, turn identity, and equal lexical counts."""
    scenes = sorted({r["scene_id"] for r in cases})
    assert len(scenes) == 48 and len(cases) == 192
    assert set(Counter(r["domain"] for r in cases).values()) == {24}
    for scene in scenes:
        by = {(r["swap"], r["group"]): r for r in cases if r["scene_id"] == scene}
        assert len(by) == 4
        for swap in (0, 1):
            left, right = by[swap, 0], by[swap, 1]
            assert left["different"] + right["different"] == 1
            assert left["messages"][:2] == right["messages"][:2]
            assert left["messages"][2] != right["messages"][2]
        for group in (0, 1):
            left, right = by[0, group], by[1, group]
            assert left["different"] + right["different"] == 1
            assert left["messages"][1:] == right["messages"][1:]
            assert left["messages"][0] != right["messages"][0]
            for r in (left, right):
                assert [m["role"] for m in r["messages"]] == ["user", "assistant", "user"]
                assert r["different"] == int(r["answers"][0] != r["answers"][1])
                assert r["clarifier_replies"][0] != r["clarifier_replies"][1]
            text0, text1 = [r["messages"][0]["content"] for r in (left, right)]
            assert Counter(re.findall(r"\w+|[^\w\s]", text0)) == Counter(re.findall(r"\w+|[^\w\s]", text1))
    return scenes


if __name__ == "__main__":
    data = build_cases()
    scenes = validate(data)
    print(f"Validated {len(data)} dialogues, {len(scenes)} independent stems, "
          f"{len(set(r['domain'] for r in data))} domains.")
