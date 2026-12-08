# Sistema de recomendación de productos con KNN

Recomendador colaborativo basado en similitud coseno entre usuarios. Para cada
usuario, busca vecinos con gustos similares y ordena los productos que todavía
no ha calificado según el promedio ponderado por similitud.

## Datos de entrada

El archivo CSV debe contener estas columnas:

| user_id | product_id | rating |
| --- | --- | ---: |
| 1 | producto_a | 5 |
| 1 | producto_b | 3 |
| 2 | producto_a | 4 |
| 2 | producto_c | 5 |

Cada fila representa una calificación. Si un usuario tiene varias filas para el
mismo producto, se usa su calificación promedio. Las columnas `user_id` y
`product_id` no pueden estar vacías y `rating` debe ser numérico y finito.

## Instalación y uso

```bash
python -m pip install -r requirements.txt
python recommendation_system.py products.csv --user-id 1 --neighbors 10 --top-k 5
```

El programa separa las interacciones por usuario para calcular Precision@K y
Recall@K, luego entrena con todos los datos y muestra las recomendaciones para
el usuario indicado. Para la evaluación, las interacciones reservadas se
consideran relevantes.