-- King of Burmecia (4-110R): EX BURST When King of Burmecia enters the field,
-- you may search for 1 [Job (Dragoon)] Forward or [Card Name (Dragoon)]
-- Forward and add it to your hand.
local function find(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ kind = "Forward", any_of = { { job = "Dragoon" }, { name = "Dragoon" } } })
    if card then ctx:add_to_hand(card) end
end

return {
    on_enter = find,
    on_ex_burst = find,
}
