#include "model/model.h"

void Model::detach(Sequence* q) {
    if (seq != q) return;
    attach(&own[on]);
    reset();
}
