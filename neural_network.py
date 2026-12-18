import pandas as pd 
import random
import math
import json

#-------------------------------
# FUNKCJE POMOCNICZE I WALIDACJA
#-------------------------------
def walidacja_danych(dane,etykiety):
    if dane.empty:
        raise ValueError("Przesłany plik jest pusty")
    brakujace = [kol for kol in etykiety if kol not in dane.columns]
    if brakujace:
        raise KeyError(
            f"Brakujące kolumny w danych: {brakujace}. "
            f"Dostępne kolumny: {list(dane.columns)}"
        )
    if dane.isna().any().any():
        raise ValueError("Plik posiada brakujące dane")
    
def minmax(df,min_val=None, max_val=None):
    if min_val is None:
        min_val = df.min()
    if max_val is None:
        max_val = df.max()
    norm = (df-min_val)/(max_val-min_val)
    return norm

def odwroc_minmax(wartosci_normalizowane,orginalne_min,orginalne_max):
    orinalne = wartosci_normalizowane * (orginalne_max-orginalne_min) + orginalne_min
    return orinalne


def train_test_split(dane,etykiety,test=0.2,ziarno=None):
    if ziarno is not None:
        random.seed(ziarno)

    l = len(dane)
    indeksy = list(range(l))
    random.shuffle(indeksy)

    podzial = int(l*(1-test))

    id_trening = indeksy[:podzial]
    id_test = indeksy[podzial:]

    if hasattr(dane, "iloc"):
        dane_trening = dane.iloc[id_trening]
        dane_test = dane.iloc[id_test]
    else:
        dane_trening = [dane[i] for i in id_trening]
        dane_test = [dane[i] for i in id_test]

    if hasattr(etykiety, "iloc"):
        etykiety_trening = etykiety.iloc[id_trening]
        etykiety_test = etykiety.iloc[id_test]
    else:
        etykiety_trening = [etykiety[i] for i in id_trening]
        etykiety_test = [etykiety[i] for i in id_test]

    return dane_trening, dane_test, etykiety_trening, etykiety_test

#---------------------------------
# FUNKCJE AKTYWACJI I ICH POCHODNE
#---------------------------------
def relu(x):
    return max(0,x)

def pochodna_relu(wartosc):
    return 1 if wartosc > 0 else 0

def leaky_relu(x, alpha=0.01):
    return max(alpha * x, x)

def pochodna_leaky_relu(x, alpha=0.01):
    return 1.0 if x > 0 else alpha


def sigmoid(x):
    return 1/(1+math.e**-x)

def liniowa(x):
    return x*1.0

def pochodna_liniowej(x):
    return 1.0

#---------------|
# Funkcje straty|
#---------------|
def mse(prognozy,prawdziwe_wartosci):
    lista_prawdziwe = []
    lista_bledow = []
    czy_lista_list = ( isinstance(prawdziwe_wartosci,list) and isinstance(prawdziwe_wartosci[0],list))
    if not czy_lista_list:
        lista_prawdziwe = [[x] for x in prawdziwe_wartosci] # zmiana z listy na liste liist zeby sie zgadzalo z tym co jest na wejsicu
    else:
        lista_prawdziwe = prawdziwe_wartosci
    lista_bledow = [[(x-y)**2 for x,y in zip(prog,wart)] for prog,wart in zip(prognozy,lista_prawdziwe)]
    suma = sum([element for podlista in lista_bledow for element in podlista]) # zmiana z listy list zeby uzyc sum
    calkowita_liczba_wartosci = sum(len(prog) for prog in prognozy)
    return suma/calkowita_liczba_wartosci

def pochodna_mse(y_pred, y_praw,n):
    return (2/n)  * (y_pred - y_praw)

POCHODNE_STRAT = {
    mse: pochodna_mse,
}

MAPA_FUNKCJI = {
    "relu": relu,
    "pochodna_relu": pochodna_relu,
    "leaky_relu": leaky_relu,
    "pochodna_leaky_relu": pochodna_leaky_relu,
    "sigmoid": sigmoid,
    "liniowa": liniowa,
    "pochodna_liniowej": pochodna_liniowej,
}

def neuron(wejscie, wagi, bias, funkcja_aktywacji):
    z = sum(w * e for w, e in zip(wagi, wejscie)) + bias
    a = funkcja_aktywacji(z)
    return z, a  # tu zmiana na zwracanie pary z - czysta suma, a - aktywacja


def warstwa(wejscie, wagi_warstwy, bias, funkcja_akt):
    wyniki = [neuron(wejscie, w, b, funkcja_akt) for w, b in zip(wagi_warstwy, bias)]

    z_lista = [z for z, a in wyniki]
    a_lista = [a for z, a in wyniki]

    return z_lista, a_lista # tu to samo co w neuronie zwraca pare listy 

def stworz_wagi(dane_wejscia,liczba_neuronow):
    liczba_wag = len(dane_wejscia[0])
    wagi = [[random.uniform(-0.2,0.2) for _ in range (liczba_wag)] for _ in range(liczba_neuronow)]
    return wagi

def stworz_biasy(liczba_neuronow):
    biasy = [random.uniform(-0.1, 0.1) for _ in range(liczba_neuronow)]
    return biasy


def wagi_he(wejscia,liczba_neuronow):
    liczba_wag = len(wejscia[0])
    odchylenie = (2/liczba_wag)**(1/2)
    wagi = [[random.gauss(0,odchylenie) for _ in range(liczba_wag)] for _ in range(liczba_neuronow)]
    return wagi

def aktualizuj_wagi(wejscie, wagi, blad, wspolczynnik_uczenia):
    for i in range(len(wagi)):
        for j in range(len(wagi[i])):
            gradient_wagi = blad[i] * wejscie[j]
            wagi[i][j] = wagi[i][j] - (wspolczynnik_uczenia * gradient_wagi)
    return wagi


def aktualizuj_biasy(biasy, blad, wspolczynnik_uczenia):
    for i in range(len(biasy)):
        biasy[i] = biasy[i] - (wspolczynnik_uczenia * blad[i])
    return biasy


def cofaj_blad(blad_nastepny, wagi_nastepne, z_obecne,funkcja_pochodna): #delta warstw uktych bez batcha
    liczba_neuronow_obecnych = len(z_obecne)
    blad_obecny = []

    for j in range(liczba_neuronow_obecnych):
        suma = 0
        for i in range(len(blad_nastepny)):
            suma += blad_nastepny[i] * wagi_nastepne[i][j]

        pochodna = funkcja_pochodna(z_obecne[j])
        blad_obecny.append(suma * pochodna)

    return blad_obecny


#=====================
#przetwarzanie wsadowe
#=====================

def warstwa_batch(batch_wejscie,wagi_warstwy,biasy,funkcja_aktywacji):
    batch_z = []
    batch_a = []
    for probka in batch_wejscie:
        z_lista,a_lista = warstwa(probka,wagi_warstwy,biasy,funkcja_aktywacji)
        batch_z.append(z_lista)
        batch_a.append(a_lista)
    return batch_z,batch_a

def delta_batch_wyjscia(batch_z_wyjscie,batch_a_wyjscie,batch_y, pochodna_akt,pochodna_loss):
    delta = []
    for a_probka,y_probka,z_probka in zip(batch_a_wyjscie,batch_y,batch_z_wyjscie):
        delta_probki =[]
        for a_n,y_n,z_n in zip (a_probka,y_probka,z_probka):
            d_L = pochodna_loss(a_n, y_n,len(batch_y))
            d_akt = pochodna_akt(z_n)
            delta_probki.append(d_L*d_akt)
        delta.append(delta_probki)

    return delta

def cofaj_blad_batch(batch_delta_nastepna,wagi_nastepne,batch_z_obecne,funckja_pochodna): # delta wartw uktych z batchem
    batch_delta_obecna = []
    for delta_nastepna, z_obecne in zip(batch_delta_nastepna,batch_z_obecne):
        d=cofaj_blad(delta_nastepna,wagi_nastepne,z_obecne,funckja_pochodna)
        batch_delta_obecna.append(d)
    return batch_delta_obecna


#aktualizuje oba naraz bo bez sensu robić jeszcze raz dwie takie same petle NIEAKTUALNE!!!!!!!!!!
# ZMIENIAM NA SAMO OBLICZANIE GRADIENTOW ZEBY OPTYMALIZATORY DODAC JAKO KLASY BO ADAM POTEM POTZREBUJE ZAPAMIETYWAC ROZNE RZECZY 

def oblicz_gradient(batch_wejscie, batch_delta, wagi):
    liczba_neuronow = len(wagi)
    liczba_wejsc = len(wagi[0])

    grad_wagi = [[0.0 for _ in range(liczba_wejsc)] for _ in range(liczba_neuronow)]
    grad_biasy = [0.0 for _ in range(liczba_neuronow)]

    for probka_x, probka_delta in zip(batch_wejscie, batch_delta):
        for i in range(liczba_neuronow):
            for j in range(liczba_wejsc):
                grad_wagi[i][j] += probka_delta[i] * probka_x[j]
            grad_biasy[i] += probka_delta[i]

    return grad_wagi, grad_biasy


#-----------------------------------
# KLASA REPERZENTUJACA JENDA WARSTWE
#-----------------------------------

class Warstwa:
    def __init__(self,liczba_wejsc,liczba_neuronow,funkcja_akt,pochodna_akt,inicjalizacja_wag=stworz_wagi):
        self.funkcja_akt = funkcja_akt
        self.pochodna_akt = pochodna_akt

        puste_wagi = [[0.0]* liczba_wejsc]

        self.wagi = inicjalizacja_wag(puste_wagi,liczba_neuronow)
        self.biasy = stworz_biasy(liczba_neuronow) 

        self.ostatnie_wejscie = None
        self.z_ostatnie = None
        self.a_ostatnie = None

    def forward(self,wejscie):
        self.ostatnie_wejscie = wejscie
        self.z_ostatnie,self.a_ostatnie = warstwa(self.ostatnie_wejscie,self.wagi,self.biasy,self.funkcja_akt)
        return self.a_ostatnie

    def forward_batch(self,batch_wejscie):
        self.ostatnie_wejscie = batch_wejscie
        self.z_ostatnie,self.a_ostatnie = warstwa_batch(batch_wejscie,self.wagi,self.biasy,self.funkcja_akt)
        return self.z_ostatnie,self.a_ostatnie

class SiecNeuronowa:
    def __init__(self):
        self.warstwy = []

    def dodaj_warstwe(self,liczba_wejsc,liczba_neurnow,funkcja_akt,pochodna_akt,inicjalizacja_wag=stworz_wagi):
        warstwa = Warstwa(liczba_wejsc,liczba_neurnow,funkcja_akt,pochodna_akt,inicjalizacja_wag)
        self.warstwy.append(warstwa)

    def forward(self,wejscie):
        obecne = wejscie
        for warstwa in self.warstwy:
            obecne = warstwa.forward(obecne)
        return obecne

    def predict(self,dane_wejsciowe):
        wyniki = []
        for wiersz in dane_wejsciowe:
            wyniki.append(self.forward(wiersz))
        return wyniki

    def fit(self,x_train,y_train,liczba_epok=100,wspolczynnik_uczenia=0.1,rozmiar_batch=32,zmniejszanie_co=20,wspolczynnik_zmniejszania=0.95,funkcja_straty=mse,optymalizator=None):
        lr = wspolczynnik_uczenia
        if optymalizator is None:
            optymalizator = SGD(lr)
        pochodna_straty = POCHODNE_STRAT[funkcja_straty]

        for epoka in range(liczba_epok): #jetem w danej eopce 
            if (epoka+1) > 0 and zmniejszanie_co and (epoka+1) % zmniejszanie_co == 0:
                optymalizator.lr *= wspolczynnik_zmniejszania
            wyniki_trening = []
            for i in range(0,len(x_train),rozmiar_batch): #w danej epoce biore pewien zakres danych
                batch_x = x_train[i:i+rozmiar_batch] # to ten zakres
                batch_y = y_train[i:i+rozmiar_batch]

                obecne_wejscie_batch = batch_x
                batch_z_lista = []
                for warstwa in self.warstwy:
                    b_z, b_a = warstwa.forward_batch(obecne_wejscie_batch)
                    batch_z_lista.append(b_z) #potrzebuje z do aktualizacji gradiwneotw i potem wag (jak wczesniej)
                    obecne_wejscie_batch = b_a

                batch_a_wyjscie = obecne_wejscie_batch
                batch_z_wyjscie = batch_z_lista[-1]

                wyniki_trening.extend(batch_a_wyjscie)

                #pocztek backproagation

                ostatnia_warstwa = self.warstwy[-1]

                delta = delta_batch_wyjscia(
                    batch_z_wyjscie,
                    batch_a_wyjscie,
                    batch_y,
                    ostatnia_warstwa.pochodna_akt,
                    pochodna_straty,
                )

                delty_warstw = [None] * len(self.warstwy)
                delty_warstw[-1] = delta

                for idx in range(len(self.warstwy) - 2, -1, -1):
                    warstwa_ob = self.warstwy[idx]
                    warstwa_nast = self.warstwy[idx+1]
                    delty_warstw[idx] = cofaj_blad_batch(delty_warstw[idx+1],warstwa_nast.wagi,warstwa_ob.z_ostatnie,warstwa_ob.pochodna_akt)

                grad_wagi = []
                grad_biasy = []

                for idx,warstwa_ob in enumerate(self.warstwy):
                    g_wagi, g_biasy = oblicz_gradient(warstwa_ob.ostatnie_wejscie,delty_warstw[idx],warstwa_ob.wagi)
                    grad_wagi.append(g_wagi)
                    grad_biasy.append(g_biasy)

                optymalizator.aktualizuj(self.warstwy,grad_wagi,grad_biasy)

            if (epoka+1) % 10 == 0:
                blad_epoki = funkcja_straty(wyniki_trening, y_train)
                print(f'Epoka {epoka+1} | Błąd: {blad_epoki} | LR: {optymalizator.lr}')


    def zapisz_do_json(self,sciezka):
        dane_modelu = {'warstwy': []}

        for warstwa in self.warstwy:
            dane_warstwy = {
                'liczba_wejsc': len(warstwa.wagi[0]),
                'liczba_neuronow': len(warstwa.wagi),
                'funkcja_akt': warstwa.funkcja_akt.__name__,
                'pochodna_akt': warstwa.pochodna_akt.__name__,
                'wagi': warstwa.wagi,
                'biasy': warstwa.biasy
                }

            dane_modelu['warstwy'].append(dane_warstwy)

        with open(sciezka,'w',encoding='utf-8') as plik:
            json.dump(dane_modelu,plik)
    @classmethod
    def wczytaj_model(cls, sciezka):
        with open(sciezka, 'r', encoding='utf-8') as plik:
            dane_modelu = json.load(plik)

        siec = cls()

        for dane_warstwy in dane_modelu['warstwy']:
            fun_akt = MAPA_FUNKCJI[dane_warstwy['funkcja_akt']]
            fun_poch = MAPA_FUNKCJI[dane_warstwy['pochodna_akt']]
            siec.dodaj_warstwe(
                dane_warstwy['liczba_wejsc'],
                dane_warstwy['liczba_neuronow'],
                fun_akt,
                fun_poch,
            )

            siec.warstwy[-1].wagi = dane_warstwy['wagi']
            siec.warstwy[-1].biasy = dane_warstwy['biasy']

        return siec

class SGD:
    def __init__(self,lr):
        self.lr = lr

    def aktualizuj(self,warstwy,grad_wagi,grad_biasy):
        for idx,warstwa in enumerate(warstwy):
            for i in range(len(warstwa.biasy)):
                warstwa.biasy[i] -= self.lr * grad_biasy[idx][i]
                for j in range(len(warstwa.wagi[0])):
                    warstwa.wagi[i][j] -= self.lr * grad_wagi[idx][i][j]

class Momentum:
    def __init__(self,lr,beta):
        self.lr = lr
        self.beta = beta

        self.v_wagi = None
        self.v_biasy = None

    def _inicjalizuj_parametry(self,warstwy):
        self.v_wagi = [[[0.0 for _ in neuron] for neuron in warstwa.wagi]for warstwa in warstwy]
        
        self.v_biasy = [[0.0 for _ in warstwa.biasy]for warstwa in warstwy]

    def aktualizuj(self,warstwy,grad_wagi,grad_biasy):
        if self.v_wagi is None:
            self._inicjalizuj_parametry(warstwy)
        for idx,warstwa in enumerate(warstwy):
            for i in range(len(warstwa.biasy)):
                self.v_biasy[idx][i] = self.beta * self.v_biasy[idx][i] + grad_biasy[idx][i]
                warstwa.biasy[i] -= self.lr * self.v_biasy[idx][i]
                for j in range(len(warstwa.wagi[0])):
                    self.v_wagi[idx][i][j] = self.beta * self.v_wagi[idx][i][j] + grad_wagi[idx][i][j] 
                    warstwa.wagi[i][j] -= self.lr * self.v_wagi[idx][i][j]

class Adam:
    def __init__(self,lr,beta1,beta2):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.t = 0
        
        self.v_wagi = None
        self.m_wagi = None
        self.v_biasy = None
        self.m_biasy = None

    def _inicjalizuj_parametry(self,warstwy):
        self.v_wagi = [[[0.0 for _ in neuron] for neuron in warstwa.wagi]for warstwa in warstwy]
        self.m_wagi = [[[0.0 for _ in neuron] for neuron in warstwa.wagi]for warstwa in warstwy]
        
        self.v_biasy = [[0.0 for _ in warstwa.biasy]for warstwa in warstwy]
        self.m_biasy = [[0.0 for _ in warstwa.biasy]for warstwa in warstwy]

    def aktualizuj(self,warstwy,grad_wagi,grad_biasy):
        if self.v_wagi is None:
            self._inicjalizuj_parametry(warstwy)

        m_hat = m / (1 - self.beta1 ** self.t)
        v_hat = v / (1 - self.beta2 ** self.t)
        for idx,warstwa in enumerate(warstwy):
            for i in range(len(warstwa.biasy)):
                self.t +=1
                self.m = self.m_wagi/(1-self.beta1**self.t)
                self.m_biasy = self.m_wagi/(1-self.beta2**self.t)
                for j in range(len(warstwa.wagi[0])):
                    self.v_wagi[idx][i][j] = self.beta1 * self.m_wagi[idx][i][j] + (1 - self.beta2) * grad_wagi[idx][i][j] 
                    warstwa.wagi[i][j] -= self.lr * self.v_wagi[idx][i][j]

                self.v_biasy[idx][i] = self.beta1 / self.v_biasy[idx][i] + grad_biasy[idx][i]
                warstwa.biasy[i] -= self.lr * self.v_biasy[idx][i]