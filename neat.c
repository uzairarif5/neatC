#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <assert.h>
#include <stdlib.h>

#define POPULATION_SIZE   150
#define MAX_NODE_ID       200
#define MAX_CONNECTION_ID 1000
#define TOTAL_INPUTS      3
#define TOTAL_OUTPUTS     1
#define MAX_GENERATIONS   300
#define ALLOW_CYCLES      false
#define CROSSOVER_PROB    0.75
#define INTER_MATE_PROB   0.001
#define ADD_NODE_PROB     0.03
#define ADD_CONN_PROB     0.05 // higher CONN_PROB gives lower avg gens
#define MUTATE_W_PROB     0.8
#define PERTURB_W_PROB    0.9
#define DISABLE_PROB      0.75
#define WEIGHT_CLAMP      4
#define SPECIES_THRES     3
#define ALLOW_SPECIATION  true
#define SEEDS             100
#define SEED_BIAS         100

static_assert((POPULATION_SIZE > 0) && (POPULATION_SIZE < UINT16_MAX));
#if (POPULATION_SIZE < UINT8_MAX)
typedef uint8_t PopulationSizeType;
#define INVALID_POPULATION_IDX UINT8_MAX
#else
typedef uint16_t PopulationSizeType;
#define INVALID_POPULATION_IDX UINT16_MAX
#endif

static_assert(MAX_NODE_ID < UINT16_MAX);
#if (MAX_NODE_ID < UINT8_MAX)
typedef uint8_t NodeSizeType;
#define INVALID_NODE_ID UINT8_MAX
#else
typedef uint16_t NodeSizeType;
#define INVALID_NODE_ID UINT16_MAX
#endif

static_assert(((MAX_NODE_ID*MAX_NODE_ID) < UINT64_MAX));
#if ((MAX_NODE_ID*MAX_NODE_ID) <= UINT16_MAX)
typedef uint16_t InnovationNumType;
#elif ((MAX_NODE_ID*MAX_NODE_ID) <= UINT32_MAX)
typedef uint32_t InnovationNumType;
#else
typedef uint64_t InnovationNumType;
#endif

typedef uint8_t NodeSizeType;
typedef uint16_t ConnectionSizeType;
typedef uint16_t GenerationType;
typedef uint8_t SeedType;

typedef struct {
  NodeSizeType nodeId;
  bool wasUsedAsOutput: 1; 
  bool wasActivated: 1; 
  enum { INPUT, OUTPUT, HIDDEN } type;
  float value;
} NodeGene;

typedef struct {
  NodeSizeType inNodeId;
  NodeSizeType outNodeId;
  float weight;
  bool expressed: 1;
  InnovationNumType innovationNum;
} ConnectionGene;

typedef struct {
  ConnectionGene connections[MAX_CONNECTION_ID];
  NodeGene nodes[MAX_NODE_ID];
  NodeSizeType nodesLookup[MAX_NODE_ID]; // input node id and get position in nodes array
  NodeSizeType nodesSize;
  ConnectionSizeType connectionsSize;
  PopulationSizeType id;
  PopulationSizeType species;
  float rawFitness;
  float outputs[4];
} Genome;

static NodeSizeType g_nextFreeNodeId;
static InnovationNumType g_nextInnovationNum;
static InnovationNumType g_innovationNumTable[MAX_NODE_ID][MAX_NODE_ID];
static InnovationNumType g_splitTable[MAX_NODE_ID][MAX_NODE_ID];
static const short g_inputs[4][2] = {{0,0}, {1,0}, {0,1}, {1,1}};
static const short g_outputs[4] = {0,1,1,0};
static Genome g_bots[POPULATION_SIZE];
static Genome g_children[POPULATION_SIZE];
static Genome g_representatives[POPULATION_SIZE];
static PopulationSizeType g_speciesSizes[POPULATION_SIZE];
static float g_speciesFitness[POPULATION_SIZE];
static struct {float highestFitness; GenerationType lastGenRecorded;} g_speciesHighestRecord[POPULATION_SIZE];
static const float g_coeffecients[2] = {1, 0.4};

static inline float getRand0And1() { return (rand() % 10000)/10000.0f; } // [0, 1)
static inline float getNewWeight() { return (2 * WEIGHT_CLAMP * getRand0And1()) - WEIGHT_CLAMP; }
static float perturbWeight(float w) { 
  float r = w + getRand0And1() - 0.5; 
  if (r < -WEIGHT_CLAMP) return -WEIGHT_CLAMP;
  return (r > WEIGHT_CLAMP) ? WEIGHT_CLAMP: r;
}

static void addConnection(Genome *genomeP, NodeSizeType inNodeId, NodeSizeType outNodeId, float w) {
  if (genomeP->connectionsSize >= MAX_CONNECTION_ID) return;

  if (g_innovationNumTable[inNodeId][outNodeId] == 0) {
    g_innovationNumTable[inNodeId][outNodeId] = g_nextInnovationNum;
    g_nextInnovationNum += 1;
  }

  ConnectionGene newConnGene = (ConnectionGene) {inNodeId, outNodeId, w, true, g_innovationNumTable[inNodeId][outNodeId]};
  genomeP->connectionsSize += 1;

  bool shiftingAhead = false;
  ConnectionGene tempConnGene, tempConnGene2;
  for (ConnectionSizeType i = 0; i < genomeP->connectionsSize; i++) {
    if (shiftingAhead) {
      tempConnGene2 = genomeP->connections[i];
      genomeP->connections[i] = tempConnGene;
      tempConnGene = tempConnGene2;
    }
    else if (outNodeId == genomeP->connections[i].inNodeId) {
      tempConnGene = genomeP->connections[i];
      genomeP->connections[i] = newConnGene;
      shiftingAhead = true;
    }
  }
  if (!shiftingAhead) genomeP->connections[genomeP->connectionsSize-1] = newConnGene;
}

static void possiblyAddConnection(Genome *genomeP) {
  if (genomeP->connectionsSize >= MAX_CONNECTION_ID) return;

  NodeGene *inNode;
  NodeGene *outNode;

  bool connExists = true;
  bool hasCycle = true;
  uint8_t counter = 0;
  while (connExists || (!ALLOW_CYCLES && hasCycle)) {
    NodeSizeType randomNodePos = (NodeSizeType) floor(genomeP->nodesSize * getRand0And1());
    inNode = &(genomeP->nodes[randomNodePos]);
    while (inNode->type == OUTPUT) {
      randomNodePos = floor(genomeP->nodesSize * getRand0And1());
      inNode = &(genomeP->nodes[randomNodePos]);
    }
    outNode = inNode;
    while (outNode->nodeId == inNode->nodeId) {
      NodeSizeType nonInputNodesNum = genomeP->nodesSize - TOTAL_INPUTS;
      randomNodePos = TOTAL_INPUTS + floor(nonInputNodesNum * getRand0And1());
      if (randomNodePos>=genomeP->nodesSize) {
        printf(
          "Error: randomNodePos>=genomeP->nodesSize\nrandomNodePos: %d, nodesSize: %d, nonInputNodesNum: %d, TOTAL_INPUTS: %d\n", 
          randomNodePos, genomeP->nodesSize, nonInputNodesNum, TOTAL_INPUTS
        );
        abort();
      }
      outNode = &(genomeP->nodes[randomNodePos]); // make outNode that is not inNode
      assert(outNode->type != INPUT);
    }

    if (genomeP->connectionsSize==0) break; 

    connExists = false;
    for (ConnectionSizeType i = 0; i < genomeP->connectionsSize; i++) {
      ConnectionGene curConnGene = genomeP->connections[i];
      if ((curConnGene.inNodeId == inNode->nodeId) && (curConnGene.outNodeId == outNode->nodeId)) {
        connExists = true;
        break;
      }
    }

    if (!connExists && !ALLOW_CYCLES) {
      hasCycle = false;
      ConnectionSizeType firstIdxWithOutNodeAsIn = genomeP->connectionsSize;
      for (ConnectionSizeType i = 0; i < genomeP->connectionsSize; i++) {
        if (outNode->nodeId == genomeP->connections[i].inNodeId) {
          firstIdxWithOutNodeAsIn = i;
          break;
        }
      }
      ConnectionSizeType lastIdxWithInNodeAsOut = 0;
      for (ConnectionSizeType i = genomeP->connectionsSize-1; i > 0; i--) {
        if (inNode->nodeId == genomeP->connections[i].outNodeId) {
          lastIdxWithInNodeAsOut = i;
          break;
        }
      }
      if (firstIdxWithOutNodeAsIn<=lastIdxWithInNodeAsOut) hasCycle = true;
    }


    counter += 1;
    if (counter > 100) return;
  } 

  addConnection(genomeP, inNode->nodeId, outNode->nodeId, getNewWeight());
}

static void addNode(Genome *genomeP) {
  if (genomeP->nodesSize >= MAX_NODE_ID) return;
  if (genomeP->connectionsSize > MAX_CONNECTION_ID-2) return;
  assert(genomeP->connectionsSize != 0);

  // In the add node mutation, an existing connection is split and the new node placed where the old connection used to be. The old connection is disabled and two new connections are added to the genome. The new connection leading into the new node receives a weight of 1, and the new connection leading out receives the same weight as the old connection. 

  NodeSizeType counterForNode = 0; // for not getting stuck in a loop
  bool validNodeFound = false;
  ConnectionGene *connToReplace;
  NodeSizeType inNodeId, outNodeId;
  NodeGene *newNode;
  while(!validNodeFound) {      
    ConnectionSizeType randomConnPos = (ConnectionSizeType) floor(genomeP->connectionsSize * getRand0And1());
    connToReplace = &(genomeP->connections[randomConnPos]);
    uint8_t counterForConn = 0;
    // make sure its an enabled connection being replaced
    while (!(connToReplace->expressed)) {
      counterForConn += 1;
      randomConnPos = (ConnectionSizeType) floor(genomeP->connectionsSize * getRand0And1());
      connToReplace = &(genomeP->connections[randomConnPos]);
      if (counterForConn > 100) return;
    }
    inNodeId = connToReplace->inNodeId;
    outNodeId = connToReplace->outNodeId;

    newNode = &(genomeP->nodes[genomeP->nodesSize]);
    newNode->type = HIDDEN;
    newNode->value = 0;
    newNode->wasActivated = false;
    validNodeFound = true;
    if ((g_splitTable[inNodeId][outNodeId] == 0) && (g_nextFreeNodeId < MAX_NODE_ID)) {
      newNode->nodeId = g_nextFreeNodeId;
      g_splitTable[inNodeId][outNodeId] = g_nextFreeNodeId;
      g_nextFreeNodeId += 1;
    }
    else if (g_splitTable[inNodeId][outNodeId] != 0) {
      newNode->nodeId = g_splitTable[inNodeId][outNodeId];
      if (genomeP->nodesLookup[newNode->nodeId] != INVALID_NODE_ID) { // needs to be INVALID_NODE_ID to replace it
        counterForNode++;
        validNodeFound = false;
      }
    }

    if (counterForNode > genomeP->nodesSize) return;
  }
  
  genomeP->nodesLookup[newNode->nodeId] = genomeP->nodesSize;
  connToReplace->expressed = false;
  genomeP->nodesSize += 1;

  addConnection(genomeP, newNode->nodeId, outNodeId, connToReplace->weight);
  addConnection(genomeP, inNodeId, newNode->nodeId, 1);
}

static float activationFunc(float x) { return 1.0 / (1.0 + exp(-4.9*x)); }

static float feedForward(Genome *b) {
  for (NodeSizeType i = 0; i < b->nodesSize; i++) b->nodes[i].wasUsedAsOutput = false;

  for (ConnectionSizeType i = 0; i < b->connectionsSize; i++) {
    ConnectionGene curConnGene = b->connections[i];
    if (!curConnGene.expressed) continue;
    NodeGene *inNode = &(b->nodes[b->nodesLookup[curConnGene.inNodeId]]);
    NodeGene *outNode = &(b->nodes[b->nodesLookup[curConnGene.outNodeId]]);
    if (!(outNode->wasUsedAsOutput)) {
      outNode->value = 0;
      outNode->wasUsedAsOutput = true;
      outNode->wasActivated = false;
    }
    if ((inNode->type != INPUT) && !(inNode->wasActivated)) {
      inNode->value = activationFunc(inNode->value);
      inNode->wasActivated = true;
    }
    outNode->value += (inNode->value * curConnGene.weight);
  }

  return activationFunc(b->nodes[TOTAL_INPUTS].value);
}

static void clone(Genome *b, Genome *original) {
  for (NodeSizeType i = 0; i < original->nodesSize; i++) b->nodes[i] = original->nodes[i];
  b->nodesSize = original->nodesSize;

  for (ConnectionSizeType i = 0; i < MAX_NODE_ID; i++) b->nodesLookup[i] = original->nodesLookup[i];

  for (ConnectionSizeType i = 0; i < original->connectionsSize; i++) b->connections[i] = original->connections[i];
  b->connectionsSize = original->connectionsSize;

  b->species = original->species;
}

static void selectRepresentatives() {
  for (PopulationSizeType r=0; r<POPULATION_SIZE; r++) {
    g_representatives[r] = (Genome) {0}; 
    g_representatives[r].id = INVALID_POPULATION_IDX;
  }
  for (PopulationSizeType i = 0; i < POPULATION_SIZE; i++) {
    if (g_speciesSizes[i] == 0) continue;
    PopulationSizeType rIdx = (PopulationSizeType) floor(g_speciesSizes[i] * getRand0And1());
    Genome *representative = nullptr;
    PopulationSizeType counter = 0;
    for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) {
      if (g_bots[b].species != i) continue;
      if (counter != rIdx) {
        counter++;
        continue;
      }
      representative = &(g_bots[b]);
      break;
    }
    assert(representative);
    clone(&(g_representatives[i]), representative);
    g_representatives[i].id = representative->id;
    g_representatives[i].species = i;
  }
}

static void initFirstGeneration() {
  for (NodeSizeType n1 = 0; n1 < MAX_NODE_ID; n1++) {
    for (NodeSizeType n2 = 0; n2 < MAX_NODE_ID; n2++) {
      g_innovationNumTable[n1][n2] = 0;
      g_splitTable[n1][n2] = 0;
    }
  }
  for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) {
    g_bots[b].species = 0;
    g_children[b].species = 0;
  }
  for (PopulationSizeType s = 0; s < POPULATION_SIZE; s++) {
    g_speciesSizes[s] = 0;
    g_speciesHighestRecord[s].highestFitness = 0;
  }
  g_speciesSizes[0] = POPULATION_SIZE;

  g_nextInnovationNum = 1;

  for (PopulationSizeType i = 0; i < POPULATION_SIZE; i++) {
    for (NodeSizeType n = 0; n < MAX_NODE_ID; n++) {
      g_bots[i].nodes[n].wasActivated = false;
      g_bots[i].nodes[n].value = 0;
    }
    for (ConnectionSizeType n = 0; n < MAX_CONNECTION_ID; n++) g_bots[i].connections[n].expressed = false;

    g_bots[i].id = i;
    g_children[i].id = i;

    for (NodeSizeType n = 0; n < TOTAL_INPUTS; n++) {
      g_bots[i].nodes[n].type = INPUT;
      g_bots[i].nodes[n].nodeId = n;
    }
    g_bots[i].nodes[TOTAL_INPUTS-1].value = 1; // bias
    
    for (NodeSizeType n = 0; n < TOTAL_OUTPUTS; n++) {
      NodeSizeType id = TOTAL_INPUTS+n;
      g_bots[i].nodes[id].type = OUTPUT;
      g_bots[i].nodes[id].nodeId = id;
    }

    g_bots[i].nodesSize = TOTAL_INPUTS+TOTAL_OUTPUTS;
    g_bots[i].connectionsSize = 0;

    for (NodeSizeType n = 0; n < g_bots[i].nodesSize; n++) g_bots[i].nodesLookup[n] = n; // for inputs and output, node position = node id
    for (NodeSizeType n = g_bots[i].nodesSize; n < MAX_NODE_ID; n++) g_bots[i].nodesLookup[n] = INVALID_NODE_ID; 

    for (NodeSizeType in = 0; in < TOTAL_INPUTS; in++) {
      for (NodeSizeType o = 0; o < TOTAL_OUTPUTS; o++) addConnection(&(g_bots[i]), in, TOTAL_INPUTS + o, getNewWeight());
    }
  }
  g_nextFreeNodeId = TOTAL_INPUTS+TOTAL_OUTPUTS;

  selectRepresentatives();
} 

static void crossover(Genome *currentBot, Genome *bestBot, Genome *secondBestBot){
  // In composing the offspring, genes are randomly chosen from either parent at matching genes, whereas all excess or disjoint genes are always included from the more fit parent.
  // For my implementation, I will use the best as base, and then maybe take from secondBest
  clone(currentBot, bestBot);

  for (ConnectionSizeType i = 0; i < currentBot->connectionsSize; i++) {
    bool sameConnExists = false;
    ConnectionSizeType j = 0;
    for (j = 0; j < secondBestBot->connectionsSize; j++) {
      if (currentBot->connections[i].innovationNum == secondBestBot->connections[j].innovationNum) {
        sameConnExists = true;
        break;
      }
    }

    if (sameConnExists) {
      if (getRand0And1() > 0.5) currentBot->connections[i].weight = secondBestBot->connections[j].weight;
      // There was a 75% chance that an inherited gene was disabled if it was disabled in either parent.
      if (
        ((!bestBot->connections[i].expressed) || (!secondBestBot->connections[j].expressed)) && 
        (getRand0And1() < DISABLE_PROB)
      ) currentBot->connections[i].expressed = false;
      else currentBot->connections[i].expressed = true;
    }
  }
}

static void mutate(Genome *b) {
  if (getRand0And1() < MUTATE_W_PROB) {
    for (ConnectionSizeType i = 0; i < b->connectionsSize; i++) {
      // There was an 80% chance of a genome having its connection weights mutated, in which case each weight had a 90% chance of being uniformly perturbed and a 10% chance of being assigned a new random value.
      if (getRand0And1() < PERTURB_W_PROB) b->connections[i].weight = perturbWeight(b->connections[i].weight);
      else b->connections[i].weight = getNewWeight();
    }
  }
  
  // In smaller populations, the probability of adding a new node was 0.03 and the probability of a new link mutation was 0.05. 
  // In the larger population, the probability of adding a new link was 0.3
  if (getRand0And1() < ADD_NODE_PROB) addNode(b);
  if (getRand0And1() < ADD_CONN_PROB) possiblyAddConnection(b);
}

static void selectBestOrdered(PopulationSizeType speciesNum, PopulationSizeType bestOrder[POPULATION_SIZE]) {
  for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) bestOrder[b] = INVALID_POPULATION_IDX;
  for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) {
    if (g_bots[b].species != speciesNum) continue;
    for (PopulationSizeType i = 0; i < POPULATION_SIZE; i++) {
      if (bestOrder[i] == INVALID_POPULATION_IDX) {
        bestOrder[i] = b;
        break;
      }
      else if (g_bots[b].rawFitness > g_bots[bestOrder[i]].rawFitness) {
        for (PopulationSizeType j = POPULATION_SIZE-2; j > i; j--) bestOrder[j] = bestOrder[j-1];
        bestOrder[i] = b;
        break;
      }
    }
  }
}

static PopulationSizeType selectParent(PopulationSizeType bestOrder[POPULATION_SIZE], PopulationSizeType excludeOutput) {
  float size = 0;
  for (PopulationSizeType i = 0; i < POPULATION_SIZE; i++) {
    if (bestOrder[i] == INVALID_POPULATION_IDX) break;
    size++;
  }

  PopulationSizeType o = (PopulationSizeType) floor(0.4 * getRand0And1() * size);
  if (bestOrder[o] == excludeOutput) {
    if (o > 0) o -= 1;
    else o += 1;
  }

  assert(bestOrder[o] != INVALID_POPULATION_IDX);

  return bestOrder[o];
}

static PopulationSizeType getBestBotIdx() {
  PopulationSizeType bestBotIdx = 0;
  for (PopulationSizeType b = 1; b < POPULATION_SIZE; b++) if (g_bots[b].rawFitness>g_bots[bestBotIdx].rawFitness) bestBotIdx = b;
  return bestBotIdx;
}

static bool makeNextGen(GenerationType g, bool allowPrint) {
  PopulationSizeType numOfSpecies = 0;
  for (PopulationSizeType s = 0; s < POPULATION_SIZE; s++) {
    if (g_speciesSizes[s] == 0) continue;
    numOfSpecies += 1;
  }

  PopulationSizeType bestBotIdx = getBestBotIdx();
  float totalFitness = 0;
  PopulationSizeType bestOrder[POPULATION_SIZE] = {0};
  for (PopulationSizeType s = 0; s < POPULATION_SIZE; s++) {
    if (g_speciesSizes[s] == 0) continue;
    selectBestOrdered(s, bestOrder);
    assert(bestOrder[0] != INVALID_POPULATION_IDX);
    assert(s == g_bots[bestOrder[0]].species);
    if (g_bots[bestOrder[0]].rawFitness > g_speciesHighestRecord[s].highestFitness) {
      g_speciesHighestRecord[s].highestFitness = g_bots[bestOrder[0]].rawFitness;
      g_speciesHighestRecord[s].lastGenRecorded = g;
    }
    else if (
      ((g-g_speciesHighestRecord[s].lastGenRecorded) > 15) && // reset species if it didn't improve in 15 generations
      (s != g_bots[bestBotIdx].species) // don't reset species if it contains highest bot
    ) {
      g_speciesHighestRecord[s].highestFitness = 0;
      g_speciesSizes[s] = 0;
      numOfSpecies -= 1;
      continue;
    }
    totalFitness += g_speciesFitness[s];
  }

  assert(numOfSpecies > 0);

  float proportions[POPULATION_SIZE] = {0};
  float largestFraction = -1;
  PopulationSizeType largestFractionSpecies = 0;
  for (PopulationSizeType s = 0; s < POPULATION_SIZE; s++) {
    if (g_speciesSizes[s] == 0) continue;
    float num = (g_speciesFitness[s]*POPULATION_SIZE)/totalFitness;
    proportions[s] = (float) floor(num);
    float frac = num - proportions[s];
    if (frac > largestFraction) {
      largestFraction = frac;
      largestFractionSpecies = s;
    }
  }

  PopulationSizeType currentSpecies = 0;
  PopulationSizeType childIdx = 0;
  PopulationSizeType childIdxClonedFromBest = POPULATION_SIZE; // keep track of which child inherited the best genes
  bool bestCloned = false; 
  selectBestOrdered(currentSpecies, bestOrder);
  while ((currentSpecies < POPULATION_SIZE) && (childIdx < POPULATION_SIZE)) {
    if (proportions[currentSpecies] <= 0) {
      currentSpecies++;
      bestCloned = false;
      if ((currentSpecies < POPULATION_SIZE) && (proportions[currentSpecies] > 0)) selectBestOrdered(currentSpecies, bestOrder);
      continue;
    }

    // clone best
    if (!bestCloned) {
      clone(&(g_children[childIdx]), &(g_bots[bestOrder[0]]));
      if (g_bots[bestOrder[0]].rawFitness == g_bots[bestBotIdx].rawFitness) childIdxClonedFromBest = childIdx;
      // ^ don't do (bestOrder[0] == bestBotIdx), because multiple bots may have the same fitness (including highest fitness), 
      // so bestBotIdx may be the first in bestOrder
      else mutate(&(g_children[childIdx]));
      if (allowPrint) printf("[%d] %d -> %d (cloned)\n", currentSpecies, bestOrder[0], childIdx);
      proportions[currentSpecies] -= 1;
      childIdx += 1;
      bestCloned = true;
      continue;
    }

    // incase there is only one member with many offsprings
    if (bestOrder[1] == INVALID_POPULATION_IDX) {
      clone(&(g_children[childIdx]), &(g_bots[bestOrder[0]]));
      mutate(&(g_children[childIdx]));
      if (allowPrint) printf("[%d] %d -> %d (mutated)\n", currentSpecies, bestOrder[0], childIdx);
      proportions[currentSpecies] -= 1;
      childIdx += 1;
      continue;
    }
    
    PopulationSizeType parent1 = selectParent(bestOrder, POPULATION_SIZE);
    PopulationSizeType parent2 = selectParent(bestOrder, parent1);
    if (g_bots[parent2].rawFitness > g_bots[parent1].rawFitness) {
      PopulationSizeType temp = parent1;
      parent1 = parent2;
      parent2 = temp;
    }

    // In each generation, 25% of offspring resulted from mutation without crossover.
    if (getRand0And1() < CROSSOVER_PROB) crossover(&(g_children[childIdx]), &(g_bots[parent1]), &(g_bots[parent2]));
    else clone(&(g_children[childIdx]), &(g_bots[parent1]));
    mutate(&(g_children[childIdx]));
    if (allowPrint) printf("[%d] (%d, %d) -> %d\n", currentSpecies, parent1, parent2, childIdx);

    proportions[currentSpecies] -= 1;
    childIdx += 1;
  }

  if (childIdx < POPULATION_SIZE) {
    assert(largestFraction >= 0);
    selectBestOrdered(largestFractionSpecies, bestOrder);
    while (childIdx < POPULATION_SIZE) {
      // incase one member
      if (bestOrder[1] == INVALID_POPULATION_IDX) {
        clone(&(g_children[childIdx]), &(g_bots[bestOrder[0]]));
        mutate(&(g_children[childIdx]));
        if (allowPrint) printf("[%d] %d -> %d (mutated)\n", largestFractionSpecies, bestOrder[0], childIdx);
      }
      else {
        // In each generation, 25% of offspring resulted from mutation without crossover.
        if (getRand0And1() < CROSSOVER_PROB) crossover(&(g_children[childIdx]), &(g_bots[bestOrder[0]]), &(g_bots[bestOrder[1]]));
        else clone(&(g_children[childIdx]), &(g_bots[bestOrder[0]]));
        mutate(&(g_children[childIdx]));
        if (allowPrint) printf("[%d] (%d, %d) -> %d\n", largestFractionSpecies, bestOrder[0], bestOrder[1], childIdx);
      }
      childIdx += 1;
    }
  }

  assert(childIdxClonedFromBest != POPULATION_SIZE);
  if (numOfSpecies >= 2) {
    for (PopulationSizeType c = 0; c < POPULATION_SIZE; c++) {
      if (c == childIdxClonedFromBest) continue; // don't change the one that was previously best
      if (getRand0And1() < INTER_MATE_PROB) {
        // get best from c's species
        PopulationSizeType childSpeciesBest = INVALID_POPULATION_IDX;
        for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) {
          if (
            (g_bots[b].species == g_children[c].species) && 
            ((childSpeciesBest == INVALID_POPULATION_IDX) || (g_bots[b].rawFitness > g_bots[childSpeciesBest].rawFitness))
          ) childSpeciesBest = b;
        }

        // get random valid species (excluding c's species)
        PopulationSizeType r = (PopulationSizeType) floor(getRand0And1() * (numOfSpecies-1));
        if (r >= g_children[c].species) r++;
        PopulationSizeType selectedSpecies = 0;
        for (PopulationSizeType s=0; s<POPULATION_SIZE; s++) {
          if (g_speciesSizes[s] == 0) continue;
          if (r==0) selectedSpecies=s;
          r--;
        }

        // get best from that species
        PopulationSizeType randomSpeciesBest = INVALID_POPULATION_IDX;
        for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) {
          if (
            (g_bots[b].species == selectedSpecies) && 
            ((randomSpeciesBest == INVALID_POPULATION_IDX) || (g_bots[b].rawFitness > g_bots[randomSpeciesBest].rawFitness))
          ) randomSpeciesBest = b;
        }

        PopulationSizeType better = randomSpeciesBest;
        PopulationSizeType worse = childSpeciesBest;
        if (g_bots[childSpeciesBest].rawFitness > g_bots[randomSpeciesBest].rawFitness) {
          better = childSpeciesBest;
          worse = randomSpeciesBest; 
        }
        crossover(&(g_children[c]), &(g_bots[better]), &(g_bots[worse]));
        if (allowPrint) printf("(%d, %d) -> %d (inter)\n", better, worse, c);
      }
    }
  }

  return false;
}

static float computeDistance(Genome *b1, Genome *b2) {
  // I'm using a different equation from NEAT
  // c0 * M/N + c1 * W
  // where N is the number of connection genes in the larger parent
  // W is the weight difference
  // M is the mismatched genes

  Genome *moreConnGenome; 
  Genome *lessConnGenome;
  if (b1->connectionsSize > b2->connectionsSize) {
    moreConnGenome = b1;
    lessConnGenome = b2;
  }
  else {
    moreConnGenome = b2;
    lessConnGenome = b1;
  }

  ConnectionSizeType N = moreConnGenome->connectionsSize;
  // N can be set to 1 if both genomes are small, i.e., consist of fewer than 20 genes
  if (N < 20) N = 1;

  ConnectionSizeType totalMatches = 0;
  float totalWeightDiff = 0;
  for (ConnectionSizeType m = 0; m < moreConnGenome->connectionsSize; m++) {
    bool match = false;
    ConnectionSizeType l;
    for (l = 0; l < lessConnGenome->connectionsSize; l++) {
      if (moreConnGenome->connections[m].innovationNum == lessConnGenome->connections[l].innovationNum) {
        match = true;
        break;
      }
    }
    if (match) {
      totalMatches += 1;
      float weightDiff = moreConnGenome->connections[m].weight - lessConnGenome->connections[l].weight;
      if (weightDiff < 0) weightDiff *= -1;
      totalWeightDiff += weightDiff;
    }
  }

  float M = (lessConnGenome->connectionsSize-totalMatches)+(moreConnGenome->connectionsSize-totalMatches);
  float avgWeightDiff = totalMatches ? totalWeightDiff/totalMatches : 0;
  return (g_coeffecients[0]*(M/N))+(g_coeffecients[1]*avgWeightDiff);
}

static void speciate() {
  if (!ALLOW_SPECIATION) {
    for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) clone(&(g_bots[b]), &(g_children[b]));
    return;
  }

  for (PopulationSizeType i=0; i<POPULATION_SIZE; i++) {
    g_speciesSizes[i] = 0;
    g_children[i].species = INVALID_POPULATION_IDX;
  }
  for (PopulationSizeType s=0; s<POPULATION_SIZE; s++) {
    if (g_representatives[s].id == INVALID_POPULATION_IDX) continue;
    for (PopulationSizeType b=0; b<POPULATION_SIZE; b++) {
      if (g_children[b].species != INVALID_POPULATION_IDX) continue;
      float distance = computeDistance(&(g_representatives[s]), &(g_children[b]));
      if (distance < SPECIES_THRES) {
        g_children[b].species = s;
        g_speciesSizes[s] += 1;
      }
    }
  }

  for (PopulationSizeType b=0; b<POPULATION_SIZE; b++) {
    if (g_children[b].species != INVALID_POPULATION_IDX) continue;
    PopulationSizeType unusedSpecies=0;
    while (g_speciesSizes[unusedSpecies]>0) unusedSpecies++;
    g_children[b].species = unusedSpecies;
    g_speciesSizes[unusedSpecies] += 1;
    // see if rest of the unslotted children can come here
    for (PopulationSizeType j=b+1; j<POPULATION_SIZE; j++) {
      if (g_children[j].species != INVALID_POPULATION_IDX) continue;
      float distance = computeDistance(&(g_children[b]), &(g_children[j]));
      if (distance < SPECIES_THRES) {
        g_children[j].species = unusedSpecies;
        g_speciesSizes[unusedSpecies] += 1;
      }
    }
  }

  for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) clone(&(g_bots[b]), &(g_children[b]));
  for (PopulationSizeType s = 0; s < POPULATION_SIZE; s++) if (g_speciesSizes[s] == 0) g_speciesHighestRecord[s].highestFitness = 0; 

  selectRepresentatives();
}

static void printGenInfo() {
  PopulationSizeType overallBest = INVALID_POPULATION_IDX;
  PopulationSizeType overallSecondBest = INVALID_POPULATION_IDX;
  for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++){
    if ((overallBest == INVALID_POPULATION_IDX) || (g_bots[b].rawFitness > g_bots[overallBest].rawFitness)) {
      overallSecondBest = overallBest;
      overallBest = b;
    }
    else if ((overallSecondBest == INVALID_POPULATION_IDX) || (g_bots[b].rawFitness > g_bots[overallSecondBest].rawFitness)) 
      overallSecondBest = b;
  }

  printf(
    "overallBest: %d, overallSecondBest: %d, g_nextFreeNodeId: %d, g_nextInnovationNum: %d\n\n", 
    overallBest, overallSecondBest, g_nextFreeNodeId, g_nextInnovationNum
  );

  for (PopulationSizeType s = 0; s < POPULATION_SIZE; s++) {
    PopulationSizeType bestHolders[POPULATION_SIZE] = {0};
    selectBestOrdered(s, bestHolders);
    if (g_speciesSizes[s] == 0) continue; 
    printf("Species %3d size: %3d ", s, g_speciesSizes[s]);
    printf("representative: %3d ", g_representatives[s].id);
    printf("best: (%3d, %3d) ", bestHolders[0], bestHolders[1]);
    printf("fitness: %.3f ", g_speciesFitness[s]);
    printf("\n");
  }
  
  printf("\n");
  

  for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++){
    printf("Bot %d: ", b);
    for (uint8_t i = 0; i < 4; i++) {
      printf("%.3f ", g_bots[b].outputs[i]);
    }
    printf("\n");
    for (PopulationSizeType i = 0; i < g_bots[b].connectionsSize; i++) {
      printf("%3d -> %3d      |", g_bots[b].connections[i].inNodeId, g_bots[b].connections[i].outNodeId);
    }
    printf("\n");
    for (PopulationSizeType i = 0; i < g_bots[b].connectionsSize; i++) {
      printf("%3d, %3d, %5.2f |", g_bots[b].connections[i].innovationNum, g_bots[b].connections[i].expressed, g_bots[b].connections[i].weight);
    }
    float adjustedFitness = g_bots[b].rawFitness/g_speciesSizes[g_bots[b].species];
    printf("\nSpecies: %d\tFitness: %.3f\tAdjustedFitness: %.3f\n\n", g_bots[b].species, g_bots[b].rawFitness, adjustedFitness);
  }
}

static void saveBestBot(PopulationSizeType bestBot) {
  FILE *file = fopen("./bestBot.dat", "wb");
  assert(file);
  fwrite(&(g_bots[bestBot]), sizeof(g_bots[bestBot]), 1, file);
  fclose(file);
  printf("Saved best bot data.\n");

  FILE *file2 = fopen("./splitTable.dat", "wb");
  assert(file2);
  fwrite(&(g_splitTable), sizeof(g_splitTable), 1, file2);
  fclose(file2);
  printf("Split table saved.\n");
}

static bool loadBestBots() {
  FILE *file = fopen("./bestBot.dat", "rb");
  if (!file) {
    printf("ERROR: cannot find ./bestBot.dat, using empty bots.\n");
    return false;
  }
  assert(fread(&(g_bots[0]), sizeof(g_bots[0]), 1, file));
  fclose(file);

  for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) g_bots[b].rawFitness = 0.0f;

  // set next node id to 1+ [highest node id]
  NodeSizeType g_nextFreeNodeId = 0;
  for (NodeSizeType n = 0; n < g_bots[0].nodesSize; n++) {
    NodeSizeType id = g_bots[0].nodes[n].nodeId;
    if (id > g_nextFreeNodeId) g_nextFreeNodeId = id;
    g_bots[0].nodesLookup[id] = n;
  }
  g_nextFreeNodeId++;
  for (NodeSizeType n = g_bots[0].nodesSize; n < MAX_NODE_ID; n++) g_bots[0].nodesLookup[g_bots[0].nodes[n].nodeId] = INVALID_NODE_ID;

  // copy best one to all
  for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) g_bots[b] = g_bots[0];

  // set next innovation num to 1+ [highest innovation num]
  ConnectionSizeType g_nextInnovationNum = 0;
  for (ConnectionSizeType c = 0; c < g_bots[0].connectionsSize; c++) 
    if (g_bots[0].connections[c].innovationNum > g_nextInnovationNum) g_nextInnovationNum = g_bots[0].connections[c].innovationNum;
  g_nextInnovationNum++;

  // set species info
  for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) {
    g_bots[b].species = 0;
    g_children[b].species = 0;
  }
  for (PopulationSizeType s = 0; s < POPULATION_SIZE; s++) {
    g_speciesSizes[s] = 0;
    g_speciesHighestRecord[s].highestFitness = 0;
  }
  g_speciesSizes[0] = POPULATION_SIZE;
  for (PopulationSizeType s = 0; s < POPULATION_SIZE; s++) g_speciesFitness[s] = 0;

  selectRepresentatives();

  // load split table
  FILE *file2 = fopen("./splitTable.dat", "rb");
  if (!file2) {
    printf("ERROR: cannot find ./splitTable.dat, using empty bots.\n");
    return false;
  }
  assert(fread(&(g_splitTable), sizeof(g_splitTable), 1, file2));
  fclose(file2);

  return true;
}

static PopulationSizeType runNeat(SeedType seed, bool allowPrint, NodeSizeType totalNodes[SEEDS], ConnectionSizeType totalConn[SEEDS][2]) {
  static char fileName[34];
  srand(seed+SEED_BIAS);
  initFirstGeneration();

  PopulationSizeType firstPass = INVALID_POPULATION_IDX;
  for (GenerationType g = 0; g < MAX_GENERATIONS; g++) {
    for (PopulationSizeType s = 0; s < POPULATION_SIZE; s++) g_speciesFitness[s] = 0;
    for (PopulationSizeType b = 0; b < POPULATION_SIZE; b++) {
      float loss = 0;
      bool possiblePass = true;
      for (uint8_t i=0; i < 4; i++) {
        g_bots[b].nodes[0].value = g_inputs[i][0];
        g_bots[b].nodes[1].value = g_inputs[i][1];
        float output = feedForward(&(g_bots[b]));
        float diff = (g_outputs[i] - output);
        float absDiff = (diff < 0) ? -diff : diff;
        if (absDiff >= 0.5) possiblePass = false;
        loss += absDiff;
        g_bots[b].outputs[i] = output;
      }
      g_bots[b].rawFitness = (4-loss)*(4-loss);
      if (possiblePass) firstPass = b;
      float adjustedFitness = g_bots[b].rawFitness/g_speciesSizes[g_bots[b].species];
      g_speciesFitness[g_bots[b].species] += adjustedFitness;
    }

    if (firstPass != INVALID_POPULATION_IDX) {
      totalNodes[seed] = g_bots[firstPass].nodesSize;
      totalConn[seed][1] = g_bots[firstPass].connectionsSize;
      totalConn[seed][0] = 0;
      for (ConnectionSizeType c = 0; c < g_bots[firstPass].connectionsSize; c++) {
        if (g_bots[firstPass].connections[c].expressed) totalConn[seed][0]++;
      }

      return g;
    }

    if (allowPrint) {
      snprintf(fileName, 34, "./logs/lastFailedGenSeed%d.txt", seed);
      freopen(fileName, "w", stdout);
      printf("Seed: %d\tGeneration: %d\n\n", seed, g);
      printGenInfo();
    }

    if (g < MAX_GENERATIONS-1) {
      bool gotReset = makeNextGen(g, allowPrint);
      if (!gotReset) speciate();
    }
  }

  return INVALID_POPULATION_IDX;
}

int main(int argc, char *argv[]) {
  SeedType seedToPrint = 99;
  if (argc >= 2) seedToPrint = atoi(argv[1]);

  PopulationSizeType passes[SEEDS] = {0};
  NodeSizeType totalNodes[SEEDS] = {0};
  ConnectionSizeType totalConn[SEEDS][2] = {0};
  PopulationSizeType totalPasses = 0;
  for (SeedType seed = 0; seed < SEEDS; seed++) {
    const bool allowPrint = (seed == seedToPrint);
    passes[seed] = runNeat(seed, allowPrint, totalNodes, totalConn);
    if (passes[seed] != INVALID_POPULATION_IDX) totalPasses +=1;
  }
  
  freopen("./logs/result.txt", "w", stdout);
  printf("Max Generation: %d\n\n", MAX_GENERATIONS);
  float avgGen = 0;
  float avgNodes = 0;
  float avgActiveConns = 0;
  float avgConns = 0;
  for (SeedType s = 0; s < SEEDS; s++) if (passes[s] != INVALID_POPULATION_IDX) {
    printf(
      "[seed %3d]\t\tlastGen: %3d\t\ttotalNodes: %3d\t\ttotalConns: %d/%d\n", 
      s, passes[s], totalNodes[s], totalConn[s][0], totalConn[s][1]
    );
    avgGen += passes[s];
    avgNodes += totalNodes[s];
    avgActiveConns += totalConn[s][0];
    avgConns += totalConn[s][1];
  }
  avgGen /= totalPasses;
  avgNodes /= totalPasses;
  avgActiveConns /= totalPasses;
  avgConns /= totalPasses;
  printf(
    "\nTotal passes: %d/%d\tavgGens: %.1f\tavgNodes: %.1f\tavgActiveConns: %.1f\tavgConns: %.1f", 
    totalPasses, SEEDS, avgGen, avgNodes, avgActiveConns, avgConns
  );

  return 0;
} 
