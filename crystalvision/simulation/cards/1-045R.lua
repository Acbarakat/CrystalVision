-- Serah: If you control [Card Name (Snow)], it cannot be chosen by your
-- opponent's abilities. ("It" is Snow: JP text reads "the [Card Name (Snow)]
-- you control cannot be chosen by your opponent's abilities".)
return {
    unselectable_by = {
        { kind = "ability", opponent = true, target_name = "Snow" },
    },
}
