-- Ranger (3-053C): Ranger cannot be chosen by your opponent's abilities.
return {
    unselectable_by = { { kind = "ability", opponent = true } },
}
