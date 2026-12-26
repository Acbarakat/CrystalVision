-- Hope (4-068H): EX BURST When Hope enters the field, you may search for 1
-- [Card Name (Alexander)] and add it to your hand.
-- 《ダル》: Choose 1 Forward. Activate it.
local FORWARD = { kind = "Forward" }
local function find_alexander(ctx)
    if ctx:may() then ctx:search_card_name("Alexander") end
end

return {
    on_enter = find_alexander,
    on_ex_burst = find_alexander,
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:activate() end
        end,
    },
}
