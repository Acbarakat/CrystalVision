-- Raubahn: EX BURST When Raubahn enters the field, choose 1 Forward you
-- control and 1 Forward opponent controls. The first one deals the second
-- damage equal to its power.
local function duel(ctx)
    local mine = ctx:choose_target({ kind = "Forward", scope = "mine" })
    local theirs = ctx:choose_target({ kind = "Forward", scope = "opponent" })
    if mine and theirs then mine:deals_damage_to(theirs, mine:power()) end
end

return {
    on_enter = duel,
    on_ex_burst = duel,
}
