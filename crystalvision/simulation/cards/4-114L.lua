-- Raiden (4-114L, Summon): Choose up to 2 Forwards opponent controls. Remove
-- the first Forward from the game, and break the other.
-- Which one is removed is decided on resolution, and a lone remaining target
-- is removed (FAQ for the identical wording on 13-127H and 13-121R; CR 2.3).
return {
    on_play = function(ctx)
        local targets = ctx:choose_targets({ kind = "Forward", scope = "opponent", count = 2, up_to = true })
        if #targets == 0 then return end
        if #targets == 1 then
            targets[1]:remove_from_game()
            return
        end
        local labels = {}
        for index, target in ipairs(targets) do
            labels[index] = "Remove " .. target:card_name() .. " from the game"
        end
        local first = ctx:choose_option(labels)
        targets[first]:remove_from_game()
        targets[3 - first]:destroy()
    end,
}
