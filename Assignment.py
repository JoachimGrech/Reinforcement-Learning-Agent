from collections import defaultdict
import math
import random

class Card:
    def __init__(self, suite, value, points):
        self.suite = suite
        self.value = value
        self.points = points

class Deck:
    def __init__(self):
        self.shuffle()
       

    def shuffle(self):
        self.cards = []
        for i in ["Hearts", "Diamonds", "Clubs", "Spades"]:
            for j in [("Ace", 1), ("2", 2), ("3", 3), ("4", 4), ("5", 5), ("6", 6), ("7", 7), ("8", 8), ("9", 9), ("10", 10), ("Jack", 10), ("Queen", 10), ("King", 10)]:
                self.cards.append(Card(i, j[0], j[1]))
        random.shuffle(self.cards)
       
       
    def draw(self):
        draw = self.cards[0]
        self.cards.pop(self.cards.index(draw))
        return draw
   

class BlackJackGame:
    def __init__(self):
        self.deck = Deck()
        self.playerCards = []
        self.playerScore = 0
        self.dealerScore = 0
        self.dealerFaceUp = 0
        self.usableAce = False
        self.gameOver = False
        self.episode = []

    def start(self):
        self.playerScore += self.deck.draw().points
        self.playerScore += self.deck.draw().points

        self.dealerFaceUp = self.deck.draw().points
        self.dealerScore += self.dealerFaceUp

    def step(self, action):
        if action == 0:
            card = self.deck.draw()
            self.playerScore += card.points
            self.playerCards.append(card)

            if card.value == "Ace":
                self.usableAce = True
                self.playerScore += 10

            if self.playerScore == 21:
                self.gameOver = True
                self.episode.append(((self.playerScore, self.dealerFaceUp, self.usableAce), action, 1))
           
            elif self.playerScore > 21:
                if self.usableAce:
                    self.playerScore -= 10
                    self.usableAce = False
                    self.episode.append(((self.playerScore, self.dealerFaceUp, self.usableAce), action, 0))
                else:
                    self.gameOver = True
                    self.episode.append(((self.playerScore, self.dealerFaceUp, self.usableAce), action, -1))
            else:
                self.episode.append(((self.playerScore, self.dealerFaceUp, self.usableAce), action, 0))

        else:
            while self.dealerScore < 17:
                self.dealerScore += self.deck.draw().points
            self.gameOver = True
            if self.dealerScore > 21 or self.dealerScore < self.playerScore:
                self.episode.append(((self.playerScore, self.dealerFaceUp, self.usableAce), action, 1))
            elif self.dealerScore > self.playerScore:
                self.episode.append(((self.playerScore, self.dealerFaceUp, self.usableAce), action, -1))
            else:
                self.episode.append(((self.playerScore, self.dealerFaceUp, self.usableAce), action, 0))

    def getState(self):
        return ((self.playerScore, self.dealerFaceUp, self.usableAce))

    def reset(self):
        self.deck.shuffle()
        self.episode = []
        self.playerCards = []
        self.playerScore = 0
        self.dealerScore = 0
        self.dealerFaceUp = 0
        self.usableAce = False
        self.gameOver = False


def mcAlgorithm(episodes = 100000, exploreStart = False):
    env = BlackJackGame()
    Q = defaultdict(lambda: [0.0, 0.0])
    returns = defaultdict(list)
    policy = {}
    totalVisits = defaultdict(int)
    results = []

    def chooseAction(state, epsilon):
        if exploreStart:
            return random.choice([0, 1])
        else:
            if random.random() < epsilon:
                return random.choice([0, 1])
            return int(Q[state][1] > Q[state][0])
       
    for k in range(1, episodes + 1):

        env.start()
       
        while not env.gameOver:
            if env.playerScore < 12:
                env.step(0)
            elif env.playerScore == 21:
                env.step(1)
            else:
                env.step(chooseAction(env.getState(), math.pow(math.e, -k/1000)))

        episode = env.episode
        results.append(episode[-1][2])
        env.reset()
       
        G = 0
        visited = set()
        for state, action, reward in reversed(episode):
            G += reward
            if (state, action) not in visited:
                visited.add((state, action))
                returns[(state, action)].append(G)
                Q[state][action] = sum(returns[(state, action)]) / len(returns[(state, action)])

        for stateAction in visited:
            totalVisits[stateAction] += 1

        if (k % 1000 == 0):
            print(f"Win count:{results.count(1)}")
            print(f"Loss count:{results.count(-1)}")
            print(f"Draw count:{results.count(0)}")
            results.clear()

    for state in Q:
        policy[state] = int(Q[state][1] > Q[state][0])

    return policy, Q
       
policy, Q = mcAlgorithm()

print(policy)

for player_sum in range(12, 21):
    for dealer_card in range(1, 11):
        state = (player_sum, dealer_card, False)
        action = policy.get(state, "-")
        print(f"{player_sum:11} | {dealer_card:12} | {action}")

def sarsaAlgorithm():
    pass

# 2.5 Q-Learning (SARSAMAX) Off-Policy Control

def qLearningAlgorithm(episodes=100000, epsilon=0.1):
    env = BlackJackGame()
    Q = defaultdict(lambda: [0.0, 0.0])
    N = defaultdict(int)
    results = []

    for k in range(1, episodes + 1):
        env.reset()
        env.start()
        state = env.getState()
        while not env.gameOver:
            eps = epsilon(k) if callable(epsilon) else epsilon
            # ε-greedy with random tie-break
            if random.random() < eps:
                action = random.choice([0, 1])
            else:
                q_hit, q_stick = Q[state]
                if q_hit == q_stick:
                    action = random.choice([0, 1])
                else:
                    action = 1 if q_stick > q_hit else 0
            # Execute action and get reward from history
            env.step(action)
            reward = env.episode[-1][2]
            new_state = env.getState()
            # Update counts and learning rate
            N[(state, action)] += 1
            alpha = 1.0 / N[(state, action)]
            # Compute target
            if env.gameOver:
                target = reward
            else:
                qn1, qn2 = Q[new_state]
                target = reward + max(qn1, qn2)
            # Q update
            Q[state][action] += alpha * (target - Q[state][action])
            state = new_state
        # Track results
        results.append(env.episode[-1][2])
        if k % 1000 == 0:
            wins = results.count(1)
            losses = results.count(-1)
            draws = results.count(0)
            print(f"Episode {k}: Wins={wins}, Losses={losses}, Draws={draws}")
            results.clear()

    # Derive policy
    policy = {s: (1 if vals[1] > vals[0] else 0) for s, vals in Q.items()}
    return policy, Q

policy_q, Q_q = qLearningAlgorithm(episodes=50000, epsilon=0.1)
print("\nLearned policy (state: playerSum, dealerFaceUp - action):")
for ps in range(12, 22):
    for dc in range(1, 11):
        q_hit, q_stick = Q_q.get((ps, dc), [0.0, 0.0])
        if q_hit == q_stick:
            action = random.choice([0, 1])
        else:
            action = 1 if q_stick > q_hit else 0
        print(f"({ps}, {dc}) - {action}")