import streamlit as st
import pandas as pd
import numpy as np
import hashlib
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Bibliophile AI",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
#  INJECT CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=DM+Sans:wght@300;400;500&display=swap');

/* ── ROOT VARIABLES ── */
:root {
    --bg:       #0d0d0d;
    --surface:  #161616;
    --card:     #1e1e1e;
    --border:   #2a2a2a;
    --gold:     #c9a84c;
    --gold-lt:  #e8c97e;
    --cream:    #f5f0e8;
    --text:     #e8e2d9;
    --muted:    #888880;
    --red:      #c94c4c;
    --green:    #4cc98b;
}

/* ── GLOBAL ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}
.block-container { padding: 2rem 3rem; max-width: 1200px; }

/* ── HERO BANNER ── */
.hero {
    background: linear-gradient(135deg, #0d0d0d 0%, #1a1208 50%, #0d0d0d 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 3.5rem 3rem;
    margin-bottom: 2.5rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: "📚";
    position: absolute;
    right: 3rem;
    top: 50%;
    transform: translateY(-50%);
    font-size: 8rem;
    opacity: 0.08;
}
.hero h1 {
    font-family: 'Playfair Display', serif;
    font-size: 3.2rem;
    font-weight: 900;
    color: var(--gold);
    margin: 0 0 0.5rem 0;
    line-height: 1.1;
    letter-spacing: -1px;
}
.hero p {
    color: var(--muted);
    font-size: 1.05rem;
    margin: 0;
    font-weight: 300;
}
.hero .accent-line {
    width: 60px;
    height: 3px;
    background: var(--gold);
    margin: 1rem 0;
    border-radius: 2px;
}

/* ── SECTION HEADINGS ── */
.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    color: var(--gold);
    margin: 2rem 0 1rem 0;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
    margin-left: 0.5rem;
}

/* ── BOOK CARDS ── */
.book-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--gold);
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
    transition: all 0.25s ease;
    position: relative;
}
.book-card:hover {
    border-left-color: var(--gold-lt);
    background: #232323;
    transform: translateX(4px);
    box-shadow: -6px 0 20px rgba(201,168,76,0.12);
}
.book-card .book-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--cream);
    margin-bottom: 0.3rem;
}
.book-card .book-author {
    color: var(--gold);
    font-size: 0.85rem;
    font-weight: 500;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.book-card .book-meta {
    display: flex;
    gap: 1rem;
    margin-top: 0.6rem;
    flex-wrap: wrap;
}
.book-card .badge {
    background: rgba(201,168,76,0.12);
    color: var(--gold);
    border: 1px solid rgba(201,168,76,0.3);
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
}
.book-card .badge.green {
    background: rgba(76,201,139,0.1);
    color: var(--green);
    border-color: rgba(76,201,139,0.3);
}
.book-card .rank-num {
    position: absolute;
    top: 1rem;
    right: 1.2rem;
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    color: var(--border);
    font-weight: 900;
    line-height: 1;
}
.stars { color: #f4c542; font-size: 0.85rem; }

/* ── STAT CARDS ── */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin-bottom: 2rem;
}
.stat-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    text-align: center;
}
.stat-card .num {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    color: var(--gold);
    font-weight: 700;
}
.stat-card .label {
    color: var(--muted);
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.2rem;
}

/* ── PLACE CARDS ── */
.place-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    display: flex;
    gap: 1rem;
    align-items: flex-start;
}
.place-icon {
    font-size: 2rem;
    min-width: 2.5rem;
    text-align: center;
}
.place-name {
    font-family: 'Playfair Display', serif;
    font-size: 1.05rem;
    color: var(--cream);
    margin-bottom: 0.2rem;
}
.place-desc {
    color: var(--muted);
    font-size: 0.85rem;
    line-height: 1.5;
}
.place-tag {
    display: inline-block;
    background: rgba(201,168,76,0.1);
    color: var(--gold);
    border: 1px solid rgba(201,168,76,0.25);
    padding: 0.15rem 0.6rem;
    border-radius: 20px;
    font-size: 0.75rem;
    margin-top: 0.5rem;
    margin-right: 0.3rem;
}

/* ── SIDEBAR ── */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }
section[data-testid="stSidebar"] .sidebar-logo {
    font-family: 'Playfair Display', serif;
    font-size: 1.5rem;
    color: var(--gold) !important;
    font-weight: 700;
}

/* ── BUTTONS ── */
.stButton > button {
    background: linear-gradient(135deg, var(--gold) 0%, #a8853a 100%) !important;
    color: #0d0d0d !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.55rem 1.5rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.3px !important;
    transition: all 0.2s ease !important;
    width: 100%;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(201,168,76,0.3) !important;
}

/* ── INPUTS ── */
.stTextInput > div > div > input,
.stSelectbox > div > div {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
}

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface);
    border-radius: 10px;
    padding: 4px;
    border: 1px solid var(--border);
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    border-radius: 7px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    background: var(--gold) !important;
    color: #0d0d0d !important;
}

/* ── ALERTS / MESSAGES ── */
.stAlert { border-radius: 10px !important; }
.auth-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.history-chip {
    display: inline-block;
    background: rgba(201,168,76,0.1);
    color: var(--gold);
    border: 1px solid rgba(201,168,76,0.25);
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.78rem;
    margin: 0.2rem 0.2rem 0 0;
}
.divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1.5rem 0;
}

/* ── MAP CONTAINER ── */
.map-wrapper {
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
    margin-top: 1rem;
}

/* ── WELCOME GATE ── */
.welcome-gate {
    text-align: center;
    padding: 4rem 2rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    margin: 2rem 0;
}
.welcome-gate h2 {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    color: var(--gold);
    margin-bottom: 0.5rem;
}
.welcome-gate p {
    color: var(--muted);
    font-size: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────
def hash_pw(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def star_rating(r: float) -> str:
    filled = round(r / 2)
    return "★" * filled + "☆" * (5 - filled)

def rating_badge_color(r: float) -> str:
    return "green" if r >= 7 else "badge"


# ─────────────────────────────────────────
#  LOAD & PROCESS DATA
# ─────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    books   = pd.read_csv("books.csv",   sep=";", encoding="latin-1",
                          engine="python", on_bad_lines="skip")
    ratings = pd.read_csv("ratings.csv", sep=";", encoding="latin-1",
                          engine="python", on_bad_lines="skip")

    df = pd.merge(ratings, books, on="ISBN")
    df = df.rename(columns={
        "Book-Title":  "title",
        "Book-Author": "author",
        "Book-Rating": "rating",
        "Year-Of-Publication": "year",
        "Publisher": "publisher",
    })

    df = df[df["rating"] > 0]
    df = df.drop_duplicates(subset=["title"])
    df = df.sample(min(6000, len(df)), random_state=42)

    # Derived columns
    df["genre"]       = "Novel"
    df["description"] = df["title"]
    for col in ["title","author","genre","description","publisher"]:
        if col in df.columns:
            df[col] = df[col].fillna("")

    df["content"] = (df["title"] + " " + df["author"] + " "
                   + df["genre"] + " " + df["description"])
    df = df[df["content"].str.strip() != ""].reset_index(drop=True)
    return df

@st.cache_resource(show_spinner=False)
def build_ml(_df):
    tfidf  = TfidfVectorizer(stop_words="english", max_features=8000, ngram_range=(1,2))
    matrix = tfidf.fit_transform(_df["content"])

    scaler = MinMaxScaler()
    _df = _df.copy()
    _df["scaled_rating"] = scaler.fit_transform(_df[["rating"]])

    km = KMeans(n_clusters=8, random_state=42, n_init=10)
    _df["cluster"] = km.fit_predict(matrix)

    svd     = TruncatedSVD(n_components=50, random_state=42)
    latent  = svd.fit_transform(matrix)
    return tfidf, matrix, latent, _df

with st.spinner("Loading intelligence…"):
    df_raw = load_data()
    tfidf, tfidf_matrix, latent_matrix, df = build_ml(df_raw)


# ─────────────────────────────────────────
#  SESSION STATE INIT
# ─────────────────────────────────────────
if "users"    not in st.session_state: st.session_state.users    = {}
if "user"     not in st.session_state: st.session_state.user     = None
if "recs"     not in st.session_state: st.session_state.recs     = None
if "rec_type" not in st.session_state: st.session_state.rec_type = ""


# ─────────────────────────────────────────
#  RECOMMENDATION ENGINES
# ─────────────────────────────────────────
def content_based(book_title: str, n: int = 6) -> pd.DataFrame:
    matches = df[df["title"] == book_title]
    if matches.empty:
        return df.sample(n)
    idx = matches.index[0]
    sim = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    sim[idx] = 0  # exclude self
    top = sim.argsort()[-n:][::-1]
    return df.iloc[top].copy()

def personalized_recommend(user: str, n: int = 6) -> pd.DataFrame:
    history = st.session_state.users[user]["history"]
    if not history:
        return df.sort_values("rating", ascending=False).head(n)

    scores = np.zeros(len(df))
    for book in history[-10:]:               # use last 10 books
        if book in df["title"].values:
            idx = df[df["title"] == book].index[0]
            scores += cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()

    # blend with rating signal
    scores += df["scaled_rating"].values * 0.3
    top = scores.argsort()[-n:][::-1]
    return df.iloc[top].copy()

def trending_books(n: int = 6) -> pd.DataFrame:
    return df.sort_values("rating", ascending=False).head(n)

def cluster_recommend(book_title: str, n: int = 6) -> pd.DataFrame:
    matches = df[df["title"] == book_title]
    if matches.empty:
        return df.sample(n)
    cluster_id = matches.iloc[0]["cluster"]
    cluster_df = df[df["cluster"] == cluster_id]
    cluster_df = cluster_df[cluster_df["title"] != book_title]
    return cluster_df.sample(min(n, len(cluster_df)))


# ─────────────────────────────────────────
#  SIDEBAR — AUTH
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sidebar-logo">📖 Bibliophile AI</p>', unsafe_allow_html=True)
    st.markdown("---")

    if st.session_state.user:
        user = st.session_state.user
        udata = st.session_state.users[user]
        st.markdown(f"### 👤 {user}")
        st.markdown(f"<small style='color:#888'>Books explored: **{len(udata['history'])}**</small>",
                    unsafe_allow_html=True)

        if udata["history"]:
            st.markdown("**Recent reads:**")
            for b in udata["history"][-4:][::-1]:
                st.markdown(f'<span class="history-chip">📗 {b[:28]}…</span>'
                            if len(b) > 28 else
                            f'<span class="history-chip">📗 {b}</span>',
                            unsafe_allow_html=True)

        st.markdown("")
        if st.button("🚪 Logout"):
            st.session_state.user = None
            st.rerun()

    else:
        tab_l, tab_r = st.tabs(["Login", "Register"])

        with tab_l:
            un_l = st.text_input("Username", key="login_un")
            pw_l = st.text_input("Password", type="password", key="login_pw")
            if st.button("Login →", key="do_login"):
                u = st.session_state.users.get(un_l)
                if u and u["password"] == hash_pw(pw_l):
                    st.session_state.user = un_l
                    st.success("Welcome back!")
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error("Invalid credentials")

        with tab_r:
            un_r = st.text_input("Choose username", key="reg_un")
            pw_r = st.text_input("Choose password", type="password", key="reg_pw")
            if st.button("Create Account →", key="do_reg"):
                if un_r in st.session_state.users:
                    st.warning("Username taken")
                elif len(un_r) < 3:
                    st.warning("Username too short")
                elif len(pw_r) < 4:
                    st.warning("Password too short")
                else:
                    st.session_state.users[un_r] = {
                        "password": hash_pw(pw_r),
                        "history": [],
                        "wishlist": [],
                    }
                    st.session_state.user = un_r
                    st.success("Account created!")
                    time.sleep(0.5)
                    st.rerun()

    st.markdown("---")
    st.markdown(f"""
    <div style='color:#555;font-size:0.75rem;text-align:center'>
        📊 {len(df):,} books · {df['author'].nunique():,} authors<br>
        ML-powered · TF-IDF + Cosine Similarity
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  HERO
# ─────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>Bibliophile AI</h1>
    <div class="accent-line"></div>
    <p>Intelligent book recommendations powered by machine learning &amp; collaborative filtering</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  STATS ROW
# ─────────────────────────────────────────
st.markdown(f"""
<div class="stat-grid">
    <div class="stat-card">
        <div class="num">{len(df):,}</div>
        <div class="label">Books Indexed</div>
    </div>
    <div class="stat-card">
        <div class="num">{df['author'].nunique():,}</div>
        <div class="label">Unique Authors</div>
    </div>
    <div class="stat-card">
        <div class="num">{df['cluster'].nunique()}</div>
        <div class="label">Genre Clusters</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  MAIN TABS
# ─────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Discover",
    "✨ For You",
    "📈 Trending",
    "📍 Read Spots — Delhi",
])


# ─────────────────────────────────────────
#  TAB 1 — CONTENT-BASED DISCOVERY
# ─────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-title">🔍 Content-Based Discovery</div>', unsafe_allow_html=True)
    st.markdown("Pick a book — our TF-IDF engine finds the most similar titles.")

    col_a, col_b = st.columns([3, 1])
    with col_a:
        selected_book = st.selectbox(
            "Choose a book you like:",
            options=[""] + sorted(df["title"].tolist()),
            key="cb_select",
        )
    with col_b:
        engine = st.selectbox("Engine:", ["TF-IDF Cosine", "Cluster Match"], key="engine")

    col_c, col_d = st.columns([1, 1])
    with col_c:
        n_recs = st.slider("Number of recommendations:", 3, 12, 6, key="n_cb")

    find_btn = st.button("🔎 Find Similar Books", key="btn_cb")

    if find_btn and selected_book:
        if st.session_state.user:
            st.session_state.users[st.session_state.user]["history"].append(selected_book)
        with st.spinner("Analysing patterns…"):
            if engine == "TF-IDF Cosine":
                recs = content_based(selected_book, n_recs)
            else:
                recs = cluster_recommend(selected_book, n_recs)

        st.markdown(f'<div class="section-title">📚 Results for «{selected_book[:40]}»</div>',
                    unsafe_allow_html=True)

        for i, (_, row) in enumerate(recs.iterrows(), 1):
            stars = star_rating(row["rating"])
            r_col = rating_badge_color(row["rating"])
            st.markdown(f"""
            <div class="book-card">
                <div class="rank-num">#{i:02d}</div>
                <div class="book-title">{row['title']}</div>
                <div class="book-author">{row['author']}</div>
                <div class="book-meta">
                    <span class="badge {r_col}">⭐ {row['rating']:.1f} / 10</span>
                    <span class="badge">{stars}</span>
                    <span class="badge">{row['genre']}</span>
                    <span class="badge">Cluster {row['cluster']}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    elif find_btn:
        st.warning("Please select a book first.")

    if not selected_book:
        st.markdown("""
        <div class="welcome-gate">
            <h2>Choose Your Gateway Book</h2>
            <p>Select any title above and we'll map the literary universe around it.</p>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────
#  TAB 2 — PERSONALISED
# ─────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-title">✨ Personalised For You</div>', unsafe_allow_html=True)

    if not st.session_state.user:
        st.markdown("""
        <div class="welcome-gate">
            <h2>Login to Unlock Personalisation</h2>
            <p>Create an account or log in from the sidebar to get recommendations tailored to your reading history.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        user = st.session_state.user
        history = st.session_state.users[user]["history"]

        st.markdown(f"Recommendations built from **{len(history)}** books in your history.")

        if history:
            st.markdown("**Your reading history:**")
            chips = "".join([
                f'<span class="history-chip">📗 {b[:25]}{"…" if len(b)>25 else ""}</span>'
                for b in history[-8:][::-1]
            ])
            st.markdown(chips, unsafe_allow_html=True)

        st.markdown("")
        n_pers = st.slider("How many recommendations?", 3, 12, 6, key="n_pers")

        if st.button("✨ Get My Recommendations", key="btn_pers"):
            with st.spinner("Crafting your reading list…"):
                recs = personalized_recommend(user, n_pers)

            st.markdown('<div class="section-title">Your Curated List</div>',
                        unsafe_allow_html=True)
            for i, (_, row) in enumerate(recs.iterrows(), 1):
                stars = star_rating(row["rating"])
                r_col = rating_badge_color(row["rating"])
                st.markdown(f"""
                <div class="book-card">
                    <div class="rank-num">#{i:02d}</div>
                    <div class="book-title">{row['title']}</div>
                    <div class="book-author">{row['author']}</div>
                    <div class="book-meta">
                        <span class="badge {r_col}">⭐ {row['rating']:.1f} / 10</span>
                        <span class="badge">{stars}</span>
                        <span class="badge">{row['genre']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)


# ─────────────────────────────────────────
#  TAB 3 — TRENDING
# ─────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-title">📈 Top Rated Books</div>', unsafe_allow_html=True)
    st.markdown("Highest-rated books in our dataset — filtered by community ratings.")

    n_trend = st.slider("Show top N books:", 5, 20, 10, key="n_trend")
    recs = trending_books(n_trend)

    for i, (_, row) in enumerate(recs.iterrows(), 1):
        stars = star_rating(row["rating"])
        st.markdown(f"""
        <div class="book-card">
            <div class="rank-num">#{i:02d}</div>
            <div class="book-title">{row['title']}</div>
            <div class="book-author">{row['author']}</div>
            <div class="book-meta">
                <span class="badge green">⭐ {row['rating']:.1f} / 10</span>
                <span class="badge">{stars}</span>
                <span class="badge">{row['genre']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────
#  TAB 4 — DELHI READ SPOTS
# ─────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-title">📍 Quiet Reading Spots in Delhi</div>',
                unsafe_allow_html=True)
    st.markdown("Can't focus at home? Discover the city's best calm spaces to lose yourself in a book.")

    place_type = st.radio(
        "Filter by type:",
        ["🏛️ Libraries", "☕ Cafes", "🍃 Parks & Gardens", "🎧 Quiet Bars"],
        horizontal=True,
        key="place_type",
    )

    PLACES = {
        "🏛️ Libraries": [
            ("Dyal Singh Public Library", "One of Delhi's oldest libraries with a vast collection and serene reading halls.", "Lodhi Road", ["Free Entry", "AC Halls", "WiFi"]),
            ("Delhi Public Library", "Multi-storey central library with newspapers, journals and a cozy atmosphere.", "S.P. Mukherjee Marg", ["Free Entry", "Multiple Floors", "Café Nearby"]),
            ("IGNCA Library", "Indira Gandhi National Centre for Arts — peaceful and scholarly.", "Janpath", ["Research Focus", "AC", "Quiet Zones"]),
            ("British Council Library", "Modern, well-lit space with premium book collection and reading rooms.", "Kasturba Gandhi Marg", ["Premium Books", "Events", "AC"]),
        ],
        "☕ Cafes": [
            ("Kunzum Travel Café", "Pay-what-you-wish café filled with travel books and maps. Deeply calming.", "Hauz Khas Village", ["Books Available", "Chill Vibe", "No Minimum Order"]),
            ("The Piano Man Jazz Club", "Quiet afternoons, soft jazz and great coffee. Perfect for reading.", "Safdarjung Enclave", ["Live Jazz Eve", "Great Coffee", "Calm Afternoons"]),
            ("Perch Wine & Coffee Bar", "Rustic colonial space with books on shelves and window seats.", "Khan Market", ["Good WiFi", "Wine & Coffee", "Cosy Nooks"]),
            ("Majnu Ka Tilla Cafes", "Tibetan quarter cafes — laid-back, cheap and wonderfully quiet.", "GTB Nagar Area", ["Budget Friendly", "Chill", "Great Tea"]),
        ],
        "🍃 Parks & Gardens": [
            ("Lodhi Garden", "Ancient tombs, manicured lawns and shaded benches — a reader's paradise.", "Lodhi Road", ["Free Entry", "Shaded Benches", "Historic"]),
            ("Sunder Nursery", "Beautifully restored Mughal-era park with amphitheatre and clean paths.", "Nizamuddin East", ["Heritage", "Open 6am–6pm", "Serene"]),
            ("Nehru Park", "Spacious lawns with trees and a calm atmosphere on weekday mornings.", "Chanakyapuri", ["Large & Spacious", "Peacocks!", "Morning Best"]),
            ("Garden of Five Senses", "Artistic landscape with nooks and sculptures ideal for quiet afternoons.", "Said-ul-Ajaib", ["Entry Fee ₹35", "Artistic", "Sunset Views"]),
        ],
        "🎧 Quiet Bars": [
            ("Ek Bar", "Stylish, low-lit cocktail bar — calm enough to read in the afternoons.", "DIZ Area, R.K. Puram", ["Craft Cocktails", "Low Music", "Intimate"]),
            ("The Vault Café", "Speakeasy-style basement bar with a quiet, intimate reading-friendly vibe.", "Connaught Place", ["Speakeasy Style", "Craft Drinks", "Quiet Evenings"]),
            ("Social (Hauz Khas)", "Co-working hybrid space with good drinks — very book-friendly afternoons.", "Hauz Khas Village", ["Co-work Vibe", "Power Sockets", "WiFi"]),
        ],
    }

    icons = {
        "🏛️ Libraries": "🏛️",
        "☕ Cafes": "☕",
        "🍃 Parks & Gardens": "🌿",
        "🎧 Quiet Bars": "🎧",
    }

    for name, desc, area, tags in PLACES[place_type]:
        tag_html = "".join([f'<span class="place-tag">{t}</span>' for t in tags])
        st.markdown(f"""
        <div class="place-card">
            <div class="place-icon">{icons[place_type]}</div>
            <div>
                <div class="place-name">{name}</div>
                <div class="place-desc">📌 {area} — {desc}</div>
                <div>{tag_html}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Google Maps embed
    map_queries = {
        "🏛️ Libraries": "libraries+in+Delhi",
        "☕ Cafes": "quiet+reading+cafes+in+Delhi",
        "🍃 Parks & Gardens": "parks+and+gardens+Delhi+reading",
        "🎧 Quiet Bars": "quiet+bars+Delhi",
    }
    q = map_queries[place_type]
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown("#### 🗺️ Explore on Map")
    st.components.v1.html(f"""
    <div style="border-radius:16px;overflow:hidden;border:1px solid #2a2a2a;">
        <iframe
            src="https://www.google.com/maps?q={q}&output=embed"
            width="100%" height="480"
            style="border:0;display:block;"
            allowfullscreen="" loading="lazy"
            referrerpolicy="no-referrer-when-downgrade">
        </iframe>
    </div>
    """, height=490)

    st.markdown("""
    <p style='color:#555;font-size:0.8rem;text-align:center;margin-top:0.5rem'>
        📌 Tip: Click any result on the map for directions, hours and reviews.
    </p>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────
st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center;color:#444;font-size:0.8rem;padding:1rem 0'>
    Built with ❤️ using Streamlit · TF-IDF · KMeans · SVD<br>
    <span style='color:#c9a84c'>Bibliophile AI</span> — Find your next great read
</div>
""", unsafe_allow_html=True)