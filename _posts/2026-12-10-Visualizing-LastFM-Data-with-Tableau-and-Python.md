---
title: Visualizing LastFM Data with Tableau and Python
date: 2026-12-10 12:00:00 -0500
toc: true
toc_sticky: true
categories: [VISUALIZATION , DEMO]
tags: [python,tableau,music data,musicbrainz]
#header:
#  image: /assets/images/2026-12-10_LastFM/Dashboard.png
---

![image-center](/assets/images/2026-12-10_LastFM/Dashboard.png ){: .align-center}
## Introduction 

I stopped using Spotify this year and have opted to self host with [Navidrome](https://www.navidrome.org/). In this post I will summarize my music listening habits from most of 2026 with Python and then I will visualize my findings with Tableau. 

My Navidrome instance is linked to my LastFM account, so anything I listen to from that server is recorded and shared with LastFM. I used a third-party tool to export my LastFM data. 

>**Remark.** I listen to a lot of "extreme" metal. If you happen to be uncomfortable with religious or morbid themes appearing in band, album, or track names then I would not recommend reading this post. That being said, the references to such themes in this post are rather tame.
{:.notice--primary}

[The Tableau Dashboard](https://public.tableau.com/views/Dec2026DashPublic/Dashboard?:language=en-US&publish=yes&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link){: .btn .btn--primary}


### Tools Utilized 

1. **Data collection:** [LastFM data export](https://lastfm.ghan.nl/export/), [MusicBrainz API](https://musicbrainz.org/doc/MusicBrainz_API) via [musicbrainzngs](https://python-musicbrainzngs.readthedocs.io/en/v0.7.1/)
2. **Processing:** Python, [pandas](https://pandas.pydata.org/docs/), Jupyter Notebook
3. **Visualization:** Tableau Public

### Pulling Data from MusicBrainz

MusicBrainz organizes music as a set of linked entities, each with its own MBID (a UUID). An **artist** has many **release groups**, which are the abstract album, like *[Hells Unholy Fire](https://musicbrainz.org/release-group/9128c8ea-fe2b-47a8-9df0-ba9d427c02ac)* as a whole.[^1] Each release group has one or more **releases**, the specific editions of that album (a vinyl pressing, a Japanese import, a remaster). A release contains **tracks**, and each track points to a **recording**, the actual piece of audio. The LastFM export already includes `artist_mbid` and `album_mbid` for most scans, so these IDs are my way into the database.[^2]

`musicbrainzngs` returns each of these entities as a nested Python dictionary, and the data I want lives in specific keys. Genres are stored as a `tag-list`, a list of dictionaries like `{"name": "death metal", "count": "4"}`, where `count` is the number of community votes. Artist locations are in the artist's `area` dictionary, which holds the area's `name` and, in most cases, an ISO country code. Track durations are in a `length` key, measured in milliseconds, on the recording (and on the track within a release). Lists in the API responses carry a `-list` suffix, such as `release-group-list`. Sub-entities like tags are only returned when I request them with the `includes` argument.

An example of an artist dictionary


The functions in the code above are mostly a way of walking down these dictionaries. For genres, `get_genre` takes the `album_mbid`, looks up the release to find its release group, then requests the release group's `tag-list`. `top_tag` picks the tag with the highest vote count. If the release lookup fails or has no tags, it falls back to browsing the artist's release groups for one with a matching title. Since an artist's top album is used for all of their plays, I only look up each unique artist once instead of once per scrobble, which keeps the number of API calls manageable. Artist areas and track durations follow the same pattern: pull the MBID from the dataframe, request the entity, and read the relevant key out of the returned dictionary.



## Data Preprocessing

```python
!uv pip install musicbrainzngs pandas matplotlib seaborn tqdm requests
import json 
import os
import csv 
import re
import time
import datetime as dt
import calendar
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns 
import numpy as np
import musicbrainzngs as mbz
import hashlib,unicodedata
import pandas as pd
import socket
import requests
from tqdm.auto import tqdm
```


```python
df = pd.read_csv("lastfm/Dec_2026/recenttracks-<username>-<unix-timestamp>.csv")
df['utc_time'] = pd.to_datetime(arg=df["utc_time"], utc=True)
df["utc_time"] = df["utc_time"].dt.tz_convert("America/New_York")
df = df[df.utc_time.dt.year == 2026] #restrict to 2026

df.loc[df.artist=='Крода','artist'] = "Kroda"
```

```python
#initialize musicbrainz API
mbz.set_useragent("LastFMTool",0.9,contact="<email>")
mbz.set_rate_limit(limit_or_interval=1.0)
```

### Lookup Tables and Primary Keys

To avoid having one wide table with redundant values, I created supporting lookup tables for artists, albums, and tracks. Each table needs a primary key, and a lot of the scrobbles in my LastFM data have no MBID, so I had to come up with an ID system of my own.

The function `assign_ids` uses the MBID as the primary key when one exists. If a name appears with an MBID on some scrobbles and without one on others, every row for that name adopts the MBID, so one artist doesn't end up split across two keys. Otherwise it builds an ID by calling `local_id`, which joins a prefix (`a`: artist, `r`: release/album, `t`: track) to the first 12 characters of a SHA-1 hash. The hash is generated from the *normalized* name: the text is converted to a standard Unicode form, lowercased, and stripped of extra whitespace, so that "Nunslaughter" and "nunslaughter " resolve to the same ID. 

Albums and tracks are only meaningful within their parent, so their hashes also include the parent's ID (artist for albums, album for tracks). This keeps two artists' self-titled albums from colliding. Because locally generated IDs aren't valid UUIDs, they fail my `valid_mbid` check, and the MusicBrainz lookups skip them automatically. 

```python
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)

def valid_mbid(x):
    return isinstance(x, str) and bool(UUID_RE.match(x.strip()))

def norm(s):
    if pd.isna(s):
        return ""
    s = unicodedata.normalize("NFKC", str(s)).casefold().strip()
    return re.sub(r"\s+", " ", s)

def local_id(prefix, *parts):
    digest = hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:12]
    return f"{prefix}-{digest}"          # e.g. "a-3f9c1b72e0aa"

def assign_ids(df, name_col, mbid_col, prefix, parent_col=None):
    parts = [df[parent_col]] if parent_col else []
    key = pd.concat(parts + [df[name_col].map(norm)], axis=1).astype(str).agg("\x1f".join, axis=1)

    # if any row in a class has a valid MBID, the whole class adopts it
    has_mbid = df[mbid_col].map(valid_mbid)
    best = df[has_mbid].groupby(key[has_mbid])[mbid_col].agg(lambda s: s.mode().iat[0])

    return key.map(best).fillna(key.map(lambda k: local_id(prefix, k)))

df["artist_id"] = assign_ids(df, "artist", "artist_mbid", "a") 
df["album_id"]  = assign_ids(df, "album",  "album_mbid",  "r", parent_col="artist_id") #r for release
df["track_id"]  = assign_ids(df, "track",  "track_mbid",  "t", parent_col="album_id")
```


## Data From Musicbrainz

### Track Durations for the Top 20 Artists 

```python
top_20_artists = list(df.artist.value_counts().nlargest(20).index)

# track duration via song and artist name
def get_track_duration_by_title(artist_name, track_title):
    if pd.isna(artist_name) or pd.isna(track_title):
        return np.nan
        
    try:
        result = mbz.search_recordings(artist=artist_name, recording=track_title, limit=1)
        recording_list = result.get("recording-list", [])
        
        if recording_list:
            recording = recording_list[0]
            length_ms = recording.get("length")
            if length_ms:
                # Convert milliseconds to minutes
                return int(length_ms) / 1000 / 60
                
        return np.nan
        
    except mbz.ResponseError as e:
        print(f"API Error for '{track_title}' by {artist_name}: {e}")
        return np.nan
    except Exception as e:
        print(f"Unexpected error: {e}")
        return np.nan


for a in top_20_artists:
    artist_tracks = df.loc[df.artist == a, ['track']].drop_duplicates()

    
    for idx, row in artist_tracks.iterrows():
        t_title = row['track']
        
        mask = (df.artist == a) & (df.track == t_title)
        
        # Fetch and assign duration
        duration = get_track_duration_by_title(a, t_title)
        df.loc[mask, "track_duration"] = duration
        
        # CRITICAL: Respect MusicBrainz rate limit (1 request per second)
        time.sleep(1.0)
```

`That took 55.76 minutes`

```python
df.loc[df.artist.isin(top_20_artists),"track_duration"].isnull().value_counts()
```

```
track_duration
False    14270
True       985
Name: count, dtype: int64
```

About 7% of our rows do not have a value for `track_duration`.


```python
df_durations = df[["track_id","track_duration"]].dropna().drop_duplicates()
df_durations.to_csv("Dec2026-Dataframes/track_durations_only.csv")
df_durations
```


|     | track_id                             | track_duration |
| --- | ------------------------------------ | -------------- |
| 0   | b7737ae6-3c55-3154-a896-fa08df4d8f5a | 11.658217      |
| 1   | 33a61088-5137-37fb-a623-a71e58214893 | 6.590667       |
| 2   | 3e3b2403-1d33-3976-a93a-7a3a1994d42a | 3.450433       |
| 3   | 7b98c8ae-c315-3bb4-a2e8-4499d07541d2 | 7.288883       |
| 4   | 50091f78-0e73-4cb9-9ac6-7308bd9a816e | 5.816667       |
| ... | ...                                  | ...            |
| 992 | t-35a49eb74cea                       | 2.366667       |
| 993 | 1f20e6f6-8ec1-4fc8-a2fa-90fdad80a32b | 3.566667       |
| 994 | 1b47b271-da0e-4b7c-b837-d8ae42553bef | 3.450000       |
| 995 | t-409578f105d6                       | 3.450000       |
| 996 | 0525dbb9-880c-4e7d-ad42-cb6de6a4f6dc | 1.005550       |




### Song / Release Genres 

Retrieving genres was trickier than anticipated. On Musicbrainz each artist has a "tag-list" that most often contains the genres of their various releases. These genres often are weighted by the community's votes, those with more votes have a higher weight. An artist's individual releases will also have a tag-list of it's own with the various genres of the tracks. 

I decided that retrieving the genre from my top album for a given artist made the most sense. TheWhile genres can vary amongst songs in a particular release, the artists I listen to tend to have *very* little variation in genre within a given release. Plus this would help reduce the number of API calls. 

Had I retrieved genres from the artist's `tag-list`, we might have ended up with whichever genre (amongst their releases) comes first alphabetically.  In some cases that results in us retrieving the incorrect genre. For example, the first genre for Havohej is "ambient" but the only release I listen to from them is a black metal release.

This method isn't faultless, I observed that Nunslaughter's Hells Unholy Fire was listed as a black metal album when sonically speaking it is clearly an (old school) death metal album. This was manually corrected by me, it is possible that there were similar errors with other artists that I did not notice. 


```python
df["genre"] = None

def top_tag(tag_list):
    if not tag_list:
        return None
    return max(tag_list, key=lambda t: int(t.get("count", 0)))["name"]

def genre_from_release(release_mbid,title=""): 
    #gets the top tag from the release group from the release_mbid (album_mbid)
    try: 
        rel = mbz.get_release_by_id(release_mbid, includes=["release-groups"])["release"]
        rg_id = rel["release-group"]["id"]
        rg = mbz.get_release_group_by_id(rg_id, includes=["tags"])["release-group"]
        return top_tag(rg.get("tag-list"))
    except mbz.ResponseError as e: 
        print(f"Look up failed for '{title}' ({release_mbid}): {e}")
    except Exception as e: 
        print(f"Look up failed for '{title}':{e!r}")
    return None

def genre_from_artist(artist_mbid,release_title): 
    try: 
        res = mbz.browse_release_groups(artist=artist_mbid,includes = ["tags"],limit=25)
        for rg in res["release-group-list"]: 
            if rg.get("title") == release_title: 
                return top_tag(rg.get("tag-list"))
    except Exception as e: 
        print(f"Artist lookup failed for {release_title}: {e!r}")
    return None 

def get_genre(artist_mbid,release_title,release_mbid=""): 
    genre = None
    if valid_mbid(release_mbid):
        genre = genre_from_release(release_mbid, release_title)
    if genre == None and valid_mbid(artist_mbid): 
        genre = genre_from_artist(artist_mbid, release_title)
    return genre



socket.setdefaulttimeout(20)  # for stalled requests


top_albums = (
    df.groupby(["artist", "artist_mbid", "album", "album_mbid"], dropna=False)
      .size().reset_index(name="plays")
      .sort_values("plays", ascending=False)
      .drop_duplicates("artist")
)

genre_cache = {}  # artist -> genre, survives if you re-run the cell

for row in tqdm(top_albums.itertuples(), total=len(top_albums)):
    if row.artist in genre_cache:
        continue
    genre_cache[row.artist] = get_genre(row.artist_mbid, row.album, row.album_mbid)

df["genre"] = df.artist.map(genre_cache)
```

### Artist Locations

While I was originally hoping to return the `City/Region,Country` for every artist that has a location on Musicbrainz, I ultimately decided to settle for each artist's country instead. In the artist dictionary object, country or continent appears under `area` while the `begin-area` key often contained cities. Tableau does not seem to do well with the `City/Region,Country` combination as I couldn't find a geographic role that utilized both the city and country. It would simply default to the country. 

The simplicity of just using `area` also makes it easier to correct erroneous values.

The `area` key is either a country, a continent for when band members exists in different countries within the same continent, or `[Worldwide]` for bands whose members are dispersed across different continents. 

Musicbrainz is not a perfect resource (understandably), some of these locations weren't accurate but the majority of them were correct. 

```python
mask = df.artist == "Kingston Wall"
res = mbz.get_artist_by_id("99614fa7-4747-43d1-a411-291cf92d7357")
res.get("artist")
```




    {'id': '99614fa7-4747-43d1-a411-291cf92d7357',
     'type': 'Group',
     'name': 'Kingston Wall',
     'sort-name': 'Kingston Wall',
     'country': 'FI',
     'area': {'id': '6a264f94-6ff1-30b1-9a81-41f7bfabd616',
      'name': 'Finland',
      'sort-name': 'Finland',
      'iso-3166-1-code-list': ['FI']},
     'disambiguation': 'Finnish psychedelic/prog rock band',
     'life-span': {'begin': '1987', 'end': '1994', 'ended': 'true'}}





```python
country_cache= {}
df["location"] = None

def get_artist_area(artist_mbid, retries=4):
    if not valid_mbid(artist_mbid):
        return None
    for attempt in range(retries):
        try:
            artist = mbz.get_artist_by_id(artist_mbid).get("artist", {})
            break
        except (mbz.NetworkError, mbz.ResponseError) as e:
            time.sleep(2 ** attempt)  # 1s, 2s, 4s, 8s
    else:
        return None  # all retries failed; leave unresolved so a rerun retries it

    area = artist.get("area")
    if area:
        return area["name"]

    return "Not found"

def get_artist_area_from_name(artist, album, retries=4):
    for attempt in range(retries):
        try:
            res = mbz.search_releases(artist=artist, release=album, limit=1)
            break
        except (mbz.NetworkError, mbz.ResponseError):
            time.sleep(2 ** attempt)
    else:
        return None

    releases = res.get("release-list", [])
    if not releases:
        return None
    credit = releases[0].get("artist-credit", [])
    if not credit:
        return None
    artist_mbid = credit[0].get("artist", {}).get("id")
    return get_artist_area(artist_mbid)

def get_area(artist, album, artist_mbid =""): 
    country = None 
    if valid_mbid(artist_mbid): 
        country = get_artist_area(artist_mbid)
    if country == None and artist: 
        country = get_artist_area_from_name(artist, album)
    return country 
    

artists = (
    df.groupby(["artist","album","artist_mbid"], dropna=False)
      #.size().reset_index(name="plays")
      #.sort_values("plays", ascending=False)
      .drop_duplicates("artist")
)

df_locations = pd.DataFrame(artists.items() columns=["album","artist_mbid"])


for row in tqdm(df_locations.itertuples(), total = len(df_locations)):
    if row.artist in country_cache: 
        continue 
    country_cache[row.artist] = get_area(row.artist, row.album, row.artist_mbid)


df["location"] = df.artist.map(country_cache)
```


### Cover Art URLs 

These URLs will be used to display a select number of album covers in our Tableau dashboard. I only retrieved the top 3 albums for each of my top 5 artists of 2026. 


```python
def cover_url(release_mbid, size="250"):
    try:
        imgs = mbz.get_image_list(release_mbid)["images"]
        front = next(i for i in imgs if i.get("front"))
        return front["thumbnails"].get(size, front["image"])
    except (mbz.ResponseError, StopIteration):
        return None

top_5 = df.value_counts(subset="artist").nlargest(5).index

top_5_covers = {}

for a in tqdm(top_5, total=len(top_5)): 
    mask = df.artist == a
    release_ids = list(df.loc[mask,"album_id"].value_counts().nlargest(3).index)
    for r in release_ids: 
        top_5_covers[r] = cover_url(r)

def resolve(u): 
    try: 
        r = requests.head(u, allow_redirects=True, timeout=10)
        return r.url if r.status_code == 200 else None
    except requests.RequestException: 
        return None

df_covers = pd.DataFrame.from_dict(top_5_covers, orient='index',columns=["url"]).reset_index(names="album_id")

df_covers["final_url"] = df_covers["url"].map(resolve)
df_covers.to_csv("Dec2026-Dataframes/covers_resolved.csv",index=False)
print(df_covers["final_url"].isna().sum(),"failed")
```
0 failed

### Exporting The Dataframes 

```python 
df_artists = df[["artist_id","artist","artist_mbid","location"]].drop_duplicates().reset_index(drop=True)
df_albums = df[["album_id","album","album_mbid","artist_id","genre"]].drop_duplicates().reset_index(drop=True)
df_tracks = df[["track_id","track","track_mbid","album_id","track_duration"]].drop_duplicates().reset_index(drop=True)

df.to_csv("Dec2026-Dataframes/master_table.csv")
df_tracks.to_csv("Dec2026-Dataframes/tracks_table.csv")
df_artists.to_csv("Dec2026-Dataframes/artists_table.csv")
df_albums.to_csv("Dec2026-Dataframes/albums_table.csv")
```



## Analyzing the Data

### Top 5 Tracks

```python 
top_5_tracks = df[df["track"] != "Intro"].value_counts(subset="track").nlargest(5).index
top_5_track_plays = df[df["track"] != "Intro"].value_counts(subset="track").nlargest(5).values

plt.barh(top_5_tracks, width=top_5_track_plays,color = 'indigo', alpha=0.5)
plt.grid(axis='x')
plt.xlabel("Plays")
plt.title("Top 5 Tracks")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
```

![image-center](/assets/images/2026-12-10_LastFM/top5_tracks_2026.png){: .align-center}



### Listening Time (top 10 Artists by plays)


```python
top_10_artists = list(df.artist.value_counts().nlargest(10).index)

top_durs = dict()

for a in top_10_artists: 
    mask = df.artist == a 
    top_durs[a] = float(df.loc[mask,"track_duration"].sum())

top_durs

df_top10_durs = pd.DataFrame.from_dict(top_durs,orient='index',columns=['duration'])
df_top10_durs["duration_hrs"] = df_top10_durs.duration/60
df_top10_durs.drop(columns="duration",inplace=True)
df_top10_durs
```

|     | artist               | duration_hr |
| --- | -------------------- | ----------- |
| 0   | Arckanum             | 146.824054  |
| 1   | Kroda                | 115.202537  |
| 2   | Departure Chandelier | 105.510657  |
| 3   | Archgoat             | 86.623803   |
| 4   | Horna                | 76.545260   |
| 5   | Inquisition          | 60.843486   |
| 6   | Angelcorpse          | 49.591227   |
| 7   | Rostorchester        | 43.338181   |
| 8   | Nunslaughter         | 29.195799   |
| 9   | Disrupt              | 13.767872   |


### Artist Count vs Percentage of Total Plays

```python
artist_total = df.artist.unique().count()

total_scrobbles = df.uts.count()

step = 5
artist_qty = 0
streams_cum = dict()

while artist_qty <= artist_total: 
    artist_qty = artist_qty + step 
    artists = df.artist.value_counts().nlargest(artist_qty).index
    
    streams_count = df.uts[df.artist.isin(artists)].count()
    streams_cum[artist_qty] = (streams_count / total_scrobbles) * 100 


df_streams = pd.DataFrame.from_dict(streams_cum, orient='index', columns=["Percentage of Streams"])
df_streams.plot(kind='line', 
                title = 'Num of Top Artists\' Contribution to Perc of Streams', 
                ylabel = 'Percentage of Streams', xlabel = "Top Artists Count",
                color='indigo',alpha=0.5)
plt.tight_layout()
plt.savefig("topartists_percofstreams.png")
plt.show()
# get me the number of top artists where we break the 99.00% of streams threshold
artist_count_99 = df_streams.index[df_streams["Percentage of Streams"] >= 99.00].min() 
perc_of_artists = (artist_count_99/artist_total) * 100

print(f"My top {artist_count_99} artists, make up {perc_of_artists:.2f}% of my artists\nThose {perc_of_artists:.2f}% of my artists account for ~99% of my streams")
```

![image-center](/assets/images/2026-12-10_LastFM/topartists_percofstreams.png){: .align-center}

    My top 200 artists, make up 66.01% of my artists
    Those 66.01% of my artists account for ~99% of my streams


### Overall Plays by Hour

What are the cumulative plays per hour in the year ? 

```python
df2.groupby("hour")["track_id"].count().plot(kind="line",
                                             ylabel= "Plays",
                                             xlabel="Hour",
                                             color="indigo",
                                             alpha=0.5,
                                             title="Overall Streams Per Hour",
                                             xticks=range(0,24,2),
                                             marker='o'
                                            )
plt.tight_layout()
plt.show()
```

![image-center](/assets/images/2026-12-10_LastFM/overall_plays_per_hour.png){: .align-center}

### Average Plays Per Hour 

```python
df2 = df.copy()
df2["hour"] = df2["utc_time"].dt.hour
df2["day"] = df2["utc_time"].dt.day_of_year

df3 = df2[["hour","day","track_id"]] 
df3 = df3.groupby(["day","hour"],as_index=False).count()
pivot_table = df3.pivot_table(columns="hour",index="day")
#reindex to represent the full 365 days in a year
pivot_table = pivot_table.reindex(index=range(1,366),fill_value=0)
#replace missing values with 0 so that denominator in mean() corresponds to full days of year
pivot_table = pivot_table.fillna(0)
pivot_table["track_id"].mean().plot(kind = 'line',
                        xlabel='Hour',
                        ylabel='Average Plays',
                        xticks= range(0,24,2),
                        title='Average Plays Per Hour',
                        color='indigo',
                        alpha=0.5,
                        marker='o'
                       )
plt.tight_layout()
plt.show()
```

![image-center](/assets/images/2026-12-10_LastFM/avg_plays_per_hour.png){: .align-center}

The hour with the highest average number of plays is 7, which we can confirm below. 

```python
max_hour = pivot_table["track_id"].mean().idxmax()
max_plays = pivot_table["track_id"].mean().max()
print(f"The hour with the highest avg number of plays is {max_hour} , with a value of {max_plays:.2f} plays.")
```
`The hour with the highest avg number of plays is 7 , with a value of 5.65 plays.`

>**Remark.** When we don't reindex the pivot table to include all days in the year, we get an average value of 6.17 plays. 
{:.notice--primary}

## Tableau Dashboard

### The Data Model
![image-center](/assets/images/2026-12-10_LastFM/tableau_data_model.png){: .align-center}

**master_table:** `uts`,`utc_time`,`artist_id`,`artist_mbid`,`album_id`,`album_mbid`,`track_id`,`track_mbid`

**artists:** `artist_id`, `artist`, `artist_mbid`, `location`

**albums:** `album_id`, `album`, `album_mbid`, `artist_id`, `genre`

**covers_resolved:** `album_id`,`url`, `final_url`

**tracks:** `track_id`, `track`, `track_mbid`, `album_id`, `track_duration`


### Visuals

**Artist Calendar**

*Tooltip*
- The date  
- Total # of plays
- The top artist (in plays)
- \# of Plays for Top Artist

*Calculated Fields*

Artist Plays That Day
```
{ FIXED DATE([Utc Time]), [Artist Id] : COUNT([Artist Id]) }
```

Max Plays That Day
```
{ FIXED DATE([Utc Time]) : MAX([Artist Plays That Day]) }
```

Top Artist Name
```
IF [Artist Plays That Day] = [Max Plays That Day] THEN [Artist] END
```



**Artist Map** 

*Tooltip*   
- Location
- Total # of Artists 
- Top Artist
- \# of Plays for Top Artist


*Calculated Fields*

Artists Plays by Location 
```
{ FIXED [Location], [Artist Id] : COUNT([Artist Id]) }
```

Top Artist in Location 
```
IF [Artists Per Location] = [Max Artist Per Location] THEN [Artist] END
```

Max Artist Per Location
```
{ FIXED [Location] : MAX([Artists Plays by Location]) }
```


## Footnotes 


[^1]: The first genre for Hells Unholy Fire is listed as black metal, it is in fact a death metal album. This demonstrates that my approach is still not without fault. 
[^2]: I am not sure how the tool chooses the `album_mbid` value from a given release group.



