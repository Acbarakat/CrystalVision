-- Restrictor (4-120R): EX BURST When Restrictor enters the field, you may
-- search for 1 [Job (Tsviets)] and add it to your hand.
local function find(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ job = "Tsviets" })
    if card then ctx:add_to_hand(card) end
end

return {
    on_enter = find,
    on_ex_burst = find,
}
