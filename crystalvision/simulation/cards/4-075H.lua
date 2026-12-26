-- Vincent (4-075H): EX BURST When Vincent enters the field, you may search for
-- 1 [Card Name (Vincent)] and add it to your hand.
-- Galian Beast 《S》《土》: Vincent gains +4000 power until the end of the turn.
local function find_vincent(ctx)
    if ctx:may() then ctx:search_card_name("Vincent") end
end

return {
    on_enter = find_vincent,
    on_ex_burst = find_vincent,
    activated = {
        cp_cost = { "Earth" },
        special_discard = true,
        on_resolve = function(ctx) ctx:source():gain_power(4000) end,
    },
}
