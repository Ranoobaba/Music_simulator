# 🎧 Model Card: Music Recommender Simulation

## 1. Model Name  

Give your model a short, descriptive name.  
Example: **VibeFinder 1.0**  

RayRay better spotify 

## 2. Intended Use  

Describe what your recommender is designed to do and who it is for. 

This recommender gives someone a short list of songs picked from a small catalog, based on the genre, mood, artist, and audio vibes they say they want.It assumes the user can describe their taste in simple numbers and labels, and that they have a pretty clear idea of what kind of song they want right now.

This is just for classroom exploration, not for real users, since the catalog is tiny and the scoring rules were tuned by hand rather than learned from real listening data.

## 3. How the Model Works  

Explain your scoring approach in simple language.  

For each song I look at a bunch of things like genre, mood, artist, energy, tempo, how happy it sounds, how danceable it is, and how acoustic it is, then I compare those to what the user said they want. Each feature gets a small score between 0 and 1 based on how close it is to the user's taste, and I combine them all with different weights to get one final score out of 1.

The starter only did a simple match on a few things, but I added a bell-curve style score for the numbers, a mood similarity table, and a smart way to compare genres based on how their songs actually sound.

---

## 4. Data  

Describe the dataset the model uses.  

The dataset has 20 songs across 13 genres (pop, lofi, rock, jazz, synthwave, ambient, folk, hip-hop, metal, electronic, country, r&b, indie pop) and 8 moods, with I added 10 new songs to the 10 starter songs. Some styles are missing, like classical, reggae, blues, and k-pop, so users who love those genres would not get good results, we can add that later TBH as the user base grows. 
---

## 5. Strengths  

Where does your system seem to work well  

The system does well when the user's favorite genre has a few songs in the catalog (like lofi or pop), because the top pick is almost always a clear match. It also does well at explaining itself, since each song shows a score plus a short list of reasons telling the user exactly which features matched.

---

## 6. Limitations and Bias

The biggest weakness I discovered is a genre cold-start bias. 7 of the 13
genres in the catalog have only one song each (rock, indie pop, hip-hop,
metal, electronic, country, r&b). The feature-based genre similarity
deliberately skips genres with fewer than two songs so we don't pretend a
single track is a trustworthy "profile" of an entire genre. The side effect
is that a rock fan gets 0 credit on the genre axis for any non-rock song,
even one that sounds stylistically adjacent. Users whose favorite genre
happens to be well-represented (lofi has 3, pop/synthwave/jazz/folk/ambient
each have 2) get richer cross-genre suggestions; users with niche tastes
get sparse, rigid results.



## 7. Evaluation

I tested four users: High-Energy Pop, Chill Lofi Study, Deep Intense Rock,
and Late-Night Synthwave (also called Maya, who has Neon Echo as her
favorite artist). For each user I ran python -m src.main and looked at
the top 3 songs and the reasons next to them.

I looked for three things. First, does the top song make sense for that
user? Second, do the second and third picks show some variety, like a
different genre that still sounds right? Third, do the reasons explain
why each song won? I also ran a small experiment. I doubled the weight of energy and cut the
weight of genre in half, then ran the recommender again. The result
surprised me. For the rock fan, a metal song and a pop song both climbed
into the top 3, because the song's sound now mattered more than its
genre name. For Maya, a pop song dropped out and an r&b song climbed in.
The system became less loyal to genre and more loyal to how a song feels.
I put the weights back to normal after the test.

The biggest surprise was that Gym Hero showed up in two of the four users
top 3. The pop fan liked it because it is pop and high energy. The rock
fan got it too because there are not many other high-energy songs in the
catalog. This is the same filter bubble problem. The fix is not to change
the math. The fix is to add more high-energy songs so Gym Hero has real
competition.


---

## 8. Future Work  

Ideas for how you would improve the model next.  

I think doing RL on the user data would be intereting checking okay, how well im actually doing and then train the model on that information, intergrating LLM's could also be fun LLMS as a judge potentially ?

---

## 9. Personal Reflection  

I enjoyed learning about spotifys complexity, and how I actually need to take into account more things than expected, I did not realize that there were some many different ambigities within this process. Like how do I actaul decide how value mood is etc. Its not somethign I have thogh about. There are alot more edges cases than I thought tbh 


