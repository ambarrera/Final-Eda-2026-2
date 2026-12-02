#include <iostream>
#include <fstream>
#include <cstdint>
#include <vector>
#include <limits>
#include <chrono>
#include <mach/mach.h>
#include <sys/resource.h>
#include "usearch/index_dense.hpp"

using namespace unum::usearch;
using namespace std;

double obtenerPicoMemoriaMB() {
    struct rusage uso;
    getrusage(RUSAGE_SELF, &uso);
    return uso.ru_maxrss / (1024.0 * 1024.0);
}

int main(){
    std::ifstream archivo("/Users/amarabarrera/usearch/datasets/fashion.fbin", std::ios::binary);
    
    if (!archivo.is_open()){
        cout << "no se pudo abrir" << endl;
        return 1;
    }
    
    cout << "se abriooooó" << endl;
    
    uint32_t n = 0;
    uint32_t dimensiones = 0;

    archivo.read((char*)&n, sizeof(n));
    archivo.read((char*)&dimensiones, sizeof(dimensiones));

    if (!archivo) {
        cout << "no se pudo leer" << endl;
        return 1;
    }

    cout << "puntos: " << n << endl;
    cout << "dimensiones: " << dimensiones << endl;
    
    /*if (n>10000){
        n = 10000;
    }*/
    
    cout << "putnos para p1: " << n << endl;
    
    size_t total = (size_t)n * dimensiones;
    vector<float> datos(total);

    archivo.read(
        (char*)datos.data(),
        total * sizeof(float)
    );

    if (!archivo) {
        cout << "no se pudieron leer todos los datos" << endl;
        return 1;
    }

    archivo.close();

    cout << "datos cargados: " << datos.size() << endl;
    
    vector<double> sumas(dimensiones, 0.0);

    for (size_t i = 0; i < n; i++){
        for (size_t d = 0; d < dimensiones; d++)
            sumas[d] += datos[i * dimensiones + d];
    }

    vector<float> centroide(dimensiones);

    for (size_t d = 0; d < dimensiones; d++){
        centroide[d] = sumas[d] / n;
    }

    cout << "centroide calculado" << endl;
    
    uint32_t s = 0;
    
    double mejorDistancia = numeric_limits<double>::max();

    for (size_t i = 0; i < n; i++){
        double distancia = 0.0;

        for (size_t d = 0; d < dimensiones; d++){
            double diferencia = datos[i * dimensiones + d] - centroide[d];
            distancia += diferencia * diferencia;
        }

        if (distancia < mejorDistancia){
            mejorDistancia = distancia;
            s = i;
        }
    }

    cout << "Punto inicial s: " << s << endl;
    cout << "Distancia al centroide: " << mejorDistancia << endl;
    
    double ramBase = obtenerPicoMemoriaMB();
    cout << "Memoria base antes del indice: " << ramBase << " MB" << endl;

    metric_punned_t metric(
        dimensiones,
        metric_kind_t::l2sq_k,
        scalar_kind_t::f32_k
    );

    auto index = index_dense_t::make(metric);

    if (!index.reserve(n)) {
        cout << "no se pudo reservar memoria" << endl;
        return 1;
    }

    for (size_t i = 0; i < n; i++) {
        float* punto = datos.data() + i * dimensiones;

        auto agregado = index.add(i, punto);

        if (agregado.error) {
            cout << "error agregando el punto " << i << endl;
            return 1;
        }
    }

    double ramTrasAdd = obtenerPicoMemoriaMB();
    cout << "memoria tras index.add: " << ramTrasAdd << " MB" << endl;
    
    cout << "Construyendo Vamana..." << endl;

    auto inicio = chrono::steady_clock::now();

    index.VamanaIndexing(30, 50, 1.5f, s);

    auto fin = chrono::steady_clock::now();

    double segundos = chrono::duration<double>(fin - inicio).count();
    
    double ramTrasVamana = obtenerPicoMemoriaMB();
    double memIndexMB = index.memory_usage() / (1024.0 * 1024.0);

    cout << "Construccion terminada" << endl;
    cout << "Tiempo: " << segundos << " segundos" << endl;
    
    auto guardado = index.save("fashion_vamana1mill.usearch");

    if (guardado.error) {
        cout << "no se pudo guardar el indice" << endl;
        return 1;
    }

    cout << "nueva prueba indice guardado" << endl;

    const size_t numQueries = 50;
    const size_t k = 50;

    vector<size_t> indicesQueries(n);
    iota(indicesQueries.begin(), indicesQueries.end(), 0);

    mt19937 gen(42);
    shuffle(indicesQueries.begin(), indicesQueries.end(), gen);

    indicesQueries.resize(numQueries);

    cout << "Queries seleccionadas: "
         << indicesQueries.size() << endl;

    // evaluacionnnnn
    size_t aciertos = 0;
    double segundosBusqueda = 0.0;

    vector<pair<float, size_t>> reales;
    reales.reserve(n - 1);

    for (size_t q = 0; q < numQueries; q++) {
        size_t idQuery = indicesQueries[q];
        const float* consulta = datos.data() + idQuery * dimensiones;

        reales.clear();

        for (size_t i = 0; i < n; i++) {
            if (i == idQuery)
                continue;

            float distancia = 0.0f;

            for (size_t d = 0; d < dimensiones; d++) {
                float diferencia =
                    consulta[d] - datos[i * dimensiones + d];

                distancia += diferencia * diferencia;
            }

            reales.push_back({distancia, i});
        }

        partial_sort(
            reales.begin(),
            reales.begin() + k,
            reales.end()
        );

        auto inicioBusqueda = chrono::steady_clock::now();

        auto resultado = index.search(consulta, k + 1);

        auto finBusqueda = chrono::steady_clock::now();

        segundosBusqueda += chrono::duration<double>(
            finBusqueda - inicioBusqueda
        ).count();

        size_t evaluados = 0;

        for (size_t r = 0; r < resultado.count; r++) {
            size_t id = get_key(resultado[r].member);

            if (id == idQuery)
                continue;

            if (evaluados == k)
                break;

            evaluados++;

            for (size_t j = 0; j < k; j++) {
                if (id == reales[j].second) {
                    aciertos++;
                    break;
                }
            }
        }

        if ((q + 1) % 50 == 0) {
            cout << "queries evaluadas: "
                 << q + 1 << " / " << numQueries << endl;
        }
    }

    double recall = static_cast<double>(aciertos) / (numQueries * k);

    cout << "aciertos: " << aciertos
         << " de " << numQueries * k << endl;

    cout << "recall@" << k << ": " << recall * 100.0 << " %" << endl;

    cout << "tiempo total de busquedas: "
         << segundosBusqueda << " segundos" << endl;

    cout << "tiempo promedio por busqueda: "
         << segundosBusqueda * 1000.0 / numQueries << " ms" << endl;
}




