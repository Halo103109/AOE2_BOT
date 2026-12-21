// One call per opportunity, one model per call. No global XS state.
// 12200..12209 = clock, sequence, fault, seat, topic, phase, due, status, log word, action.
void abReply(int statusCode = 0, int choice = -1) {
    int word = 0;
    word = xsGetGoal(12201) * 100000 + xsGetGoal(12203) * 1000 + xsGetGoal(12204) * 100;
    word = word + (choice + 1) * 10 + statusCode;
    xsSetGoal(12207, statusCode);
    xsSetGoal(12208, word);
    xsSetGoal(12209, choice);
    xsSetGoal(12205, 2);
}

void abPulse() {
    int seqNo = 0;
    int topic = 0;
    int expected = -1;
    int picked = -1;
    int seat = 0;
    int cycle = 0;
    int idx = 0;
    seqNo = xsGetGoal(12201);
    seat = xsGetGoal(12203);
    if (xsGetGoal(12205) != 0 || xsGetGoal(12202) != 0 || seqNo < 1 || seqNo > 21000 ||
        seat < 1 || seat > 99 || xsGetGoal(12200) < 0) {
        return;
    }
    if (seqNo == 1) {
        xsSetGoal(12234, seat);
    }
    if (xsGetGoal(12234) != seat || xsGetGoal(12235) != seqNo - 1) {
        return;
    }
    xsSetGoal(12235, seqNo);
    xsSetGoal(12231, -1);
    xsSetGoal(12236, -1);
    xsSetGoal(12237, -1);
    xsSetGoal(12238, -1);
    xsSetGoal(12239, -1);
    xsSetGoal(12700, -1);
    xsSetGoal(12701, 0);
    if (seqNo <= 31) {
        xsSetGoal(12206, xsGetGoal(12200) + 1);
        expected = abProbe(seqNo);
        topic = xsGetGoal(12204);
        abInfer(topic);
        picked = xsGetGoal(12700);
        if (expected < 0 || picked != expected || xsGetGoal(12701) != 2) {
            xsSetGoal(12202, 1);
            abReply(2, -1);
            return;
        }
        abReply(1, picked);
        return;
    }
    cycle = seqNo - 31 - 1;
    topic = cycle % 5 + 1;
    xsSetGoal(12204, topic);
    xsSetGoal(12206, xsGetGoal(12200) + 4);
    xsSetGoal(12220, 0);
    xsSetGoal(12221, 1);
    if (topic == 2) {
        xsSetGoal(12221, 3 - (cycle / 5) % 2);
    }
    xsSetGoal(12222, -1);
    xsSetGoal(12223, -1);
    xsSetGoal(12224, -1);
    xsSetGoal(12225, -1);
    xsSetGoal(12226, -1);
    xsSetGoal(12227, -1);
    xsSetGoal(12228, 0);
    xsSetGoal(12230, -1);
    xsSetGoal(12232, -1);
    xsSetGoal(12233, -1);
    while (idx < 9) {
        xsSetGoal(12240 + idx, -1);
        idx = idx + 1;
    }
    abReset(topic);
    if (xsGetGoal(12701) == 1) {
        xsSetGoal(12205, 1);
    }
}
