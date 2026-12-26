-- Hien (17-016L): If you control 5 or more Fire Characters and/or [Category
-- (XIV)] Characters, Hien gains Haste.
-- When Hien attacks, activate all the [Category (XIV)] Forwards you control.
-- Until the end of the turn, they gain "This Forward can attack twice in the
-- same turn." This effect will trigger only once per turn.
return {
    conditional_keywords = {
        {
            keyword = "Haste",
            condition = {
                scope = "mine",
                any_of = { { element = "Fire" }, { category = "XIV" } },
                min = 5,
            },
        },
    },
    on_attack = function(ctx)
        if not ctx:mark_once_per_turn("hien") then return end
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine", category = "XIV", snapshot = true })) do
            forward:activate()
            forward:set_attack_limit(2)
        end
    end,
}
