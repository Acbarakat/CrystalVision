-- Summoner (4-136C): 《ダル》, put Summoner into the Break Zone: Choose 1 Summon
-- of cost 3 or less. Cancel its effect.
local function cheap(item) return item.card.cost <= 3 end

return {
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx)
            for item in python.iter(ctx.game.state.stack) do
                if item.kind == "summon" and cheap(item) then return true end
            end
            return false
        end,
        on_resolve = function(ctx) ctx:cancel_summon(cheap) end,
    },
}
