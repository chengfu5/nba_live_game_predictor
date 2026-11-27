"""ESPN fallback for live play-by-play and box score data.

Used when the NBA CDN live feeds (cdn.nba.com/static/json/liveData/...) are
unreachable. ESPN's site API is public but undocumented and unofficial, so
treat it as a best-effort backup rather than a primary source.

Everything here returns data reshaped to match the NBA CDN feeds, so callers
can feed it into the same parsing/model code:
  - plays   -> list of dicts like the CDN playbyplay `game.actions`
  - box     -> dict like the CDN boxscore `game` ({'homeTeam': {'players': [...]}, ...})
"""
import re

import requests

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"

# ESPN team abbreviations that differ from NBA tricodes.
ESPN_TO_NBA_TRICODE = {
    'GS': 'GSW',
    'NO': 'NOP',
    'NY': 'NYK',
    'SA': 'SAS',
    'UTAH': 'UTA',
    'WSH': 'WAS',
}

# (game_date, home_tricode, away_tricode) -> ESPN event id
_event_id_cache = {}


def _nba_tricode(espn_abbr):
    return ESPN_TO_NBA_TRICODE.get(espn_abbr, espn_abbr)


def _to_int(value, default=0):
    try:
        return int(str(value).replace('+', ''))
    except (TypeError, ValueError):
        return default


def _to_iso_clock(display_value):
    """Convert ESPN clock ('7:38' or '58.9') to the CDN format ('PT07M38.00S')."""
    if not isinstance(display_value, str):
        return 'PT00M00.00S'
    match = re.fullmatch(r'(?:(\d+):)?(\d+)(?:\.(\d+))?', display_value.strip())
    if not match:
        return 'PT00M00.00S'
    mins = int(match.group(1) or 0)
    secs = int(match.group(2))
    frac = (match.group(3) or '0')[:2].ljust(2, '0')
    return f"PT{mins:02d}M{secs:02d}.{frac}S"


ESPN_GAME_ID_PREFIX = 'espn-'


def _status_text(status_type):
    """Map ESPN status to ScoreboardV2-style GAME_STATUS_TEXT ('7:00 PM ET', 'Final', ...)."""
    short = status_type.get('shortDetail', '')
    if status_type.get('completed'):
        return short if short.startswith('Final') else 'Final'
    if status_type.get('state') == 'pre':
        # '11/27 - 7:00 PM EST' -> '7:00 PM ET'
        return short.split(' - ', 1)[-1].replace(' EST', ' ET').replace(' EDT', ' ET')
    return short  # in progress, e.g. '5:12 - 3rd' or 'Halftime'


def _record(competitor):
    for rec in competitor.get('records', []):
        if rec.get('type') == 'total':
            wins, _, losses = rec.get('summary', '').partition('-')
            return _to_int(wins), _to_int(losses)
    return 0, 0


def fetch_espn_games(game_date, timeout=10):
    """List games on a date (YYYY-MM-DD) as ScoreboardV2-style records.

    GAME_ID is the ESPN event id prefixed with 'espn-', so callers can tell
    these games have no NBA game id and must use ESPN for live data too.
    """
    resp = requests.get(f"{ESPN_BASE}/scoreboard",
                        params={'dates': game_date.replace('-', '')}, timeout=timeout)
    resp.raise_for_status()

    games = []
    for event in resp.json().get('events', []):
        competition = (event.get('competitions') or [{}])[0]
        sides = {c.get('homeAway'): c for c in competition.get('competitors', [])}
        if 'home' not in sides or 'away' not in sides:
            continue
        home_tricode = _nba_tricode(sides['home'].get('team', {}).get('abbreviation', ''))
        away_tricode = _nba_tricode(sides['away'].get('team', {}).get('abbreviation', ''))
        _event_id_cache[(game_date, home_tricode, away_tricode)] = event['id']
        home_wins, home_losses = _record(sides['home'])
        away_wins, away_losses = _record(sides['away'])
        games.append({
            'GAME_ID': f"{ESPN_GAME_ID_PREFIX}{event['id']}",
            'GAME_DATE_EST': game_date,
            'HOME_TEAM_ABBREVIATION': home_tricode,
            'VISITOR_TEAM_ABBREVIATION': away_tricode,
            'GAME_STATUS_TEXT': _status_text(competition.get('status', event.get('status', {})).get('type', {})),
            'HOME_WINS': home_wins, 'HOME_LOSSES': home_losses,
            'AWAY_WINS': away_wins, 'AWAY_LOSSES': away_losses,
        })
    return games


def find_espn_event_id(game_date, home_tricode, away_tricode, timeout=10):
    """Find the ESPN event id for a game, matched on date (YYYY-MM-DD) and NBA tricodes."""
    key = (game_date, home_tricode, away_tricode)
    if key in _event_id_cache:
        return _event_id_cache[key]

    resp = requests.get(f"{ESPN_BASE}/scoreboard",
                        params={'dates': game_date.replace('-', '')}, timeout=timeout)
    resp.raise_for_status()

    for event in resp.json().get('events', []):
        competitors = (event.get('competitions') or [{}])[0].get('competitors', [])
        sides = {c.get('homeAway'): _nba_tricode(c.get('team', {}).get('abbreviation', ''))
                 for c in competitors}
        if sides.get('home') == home_tricode and sides.get('away') == away_tricode:
            _event_id_cache[key] = event['id']
            return event['id']
    return None


def _play_to_action(play):
    """Map an ESPN play to the fields the dashboard/model read from a CDN action."""
    action = {
        'period': _to_int(play.get('period', {}).get('number')),
        'clock': _to_iso_clock(play.get('clock', {}).get('displayValue')),
        'scoreHome': play.get('homeScore'),
        'scoreAway': play.get('awayScore'),
        'description': play.get('text', ''),
        'actionType': '',
        'subType': '',
    }
    if play.get('type', {}).get('text') == 'End Game':
        action['actionType'], action['subType'] = 'game', 'end'
    return action


def _split_made_attempted(value):
    made, _, attempted = str(value or '').partition('-')
    return _to_int(made), _to_int(attempted)


def _team_box_players(team_block):
    """Map an ESPN boxscore team block to CDN-style player dicts."""
    stat_group = (team_block.get('statistics') or [{}])[0]
    keys = stat_group.get('keys', [])
    players = []
    for entry in stat_group.get('athletes', []):
        raw = dict(zip(keys, entry.get('stats', [])))
        fgm, fga = _split_made_attempted(raw.get('fieldGoalsMade-fieldGoalsAttempted'))
        tpm, tpa = _split_made_attempted(raw.get('threePointFieldGoalsMade-threePointFieldGoalsAttempted'))
        ftm, fta = _split_made_attempted(raw.get('freeThrowsMade-freeThrowsAttempted'))
        minutes = _to_int(raw.get('minutes'))
        players.append({
            'name': entry.get('athlete', {}).get('displayName', 'N/A'),
            'status': 'Starter' if entry.get('starter') else 'Bench',
            'statistics': {
                'minutes': f"PT{minutes}M00.00S" if minutes else 'PT0M0.0S',
                'points': _to_int(raw.get('points')),
                'reboundsTotal': _to_int(raw.get('rebounds')),
                'assists': _to_int(raw.get('assists')),
                'steals': _to_int(raw.get('steals')),
                'blocks': _to_int(raw.get('blocks')),
                'foulsPersonal': _to_int(raw.get('fouls')),
                'fieldGoalsMade': fgm, 'fieldGoalsAttempted': fga,
                'threePointersMade': tpm, 'threePointersAttempted': tpa,
                'freeThrowsMade': ftm, 'freeThrowsAttempted': fta,
                'plusMinusPoints': _to_int(raw.get('plusMinus')),
            },
        })
    return players


def fetch_espn_game(game_date, home_tricode, away_tricode, timeout=10, event_id=None):
    """Fetch a game from ESPN and return (actions, box_game_data) in NBA CDN shape.

    Pass event_id when it is already known; otherwise the game is matched on
    date and tricodes. Raises LookupError if no matching ESPN event is found,
    and requests.RequestException on network/HTTP errors.
    """
    event_id = event_id or find_espn_event_id(game_date, home_tricode, away_tricode, timeout=timeout)
    if not event_id:
        raise LookupError(f"No ESPN event for {away_tricode} @ {home_tricode} on {game_date}")

    resp = requests.get(f"{ESPN_BASE}/summary", params={'event': event_id}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    actions = [_play_to_action(p) for p in data.get('plays', [])]

    competitors = (data.get('header', {}).get('competitions') or [{}])[0].get('competitors', [])
    side_by_team_id = {c.get('id'): c.get('homeAway') for c in competitors}
    box_game_data = {}
    for team_block in data.get('boxscore', {}).get('players', []):
        side = side_by_team_id.get(team_block.get('team', {}).get('id'))
        if side in ('home', 'away'):
            box_game_data[f'{side}Team'] = {'players': _team_box_players(team_block)}

    return actions, box_game_data
