-- Lich (4-046R, Summon): Deal each Forward opponent controls damage equal to
-- half of its power (round up to the nearest 1000).
return {
    on_play = function(ctx)
        local hits = {}
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
            hits[#hits + 1] = { forward, math.ceil(forward:power() / 2000) * 1000 }
        end
        for _, hit in ipairs(hits) do hit[1]:deal_damage(hit[2]) end
    end,
}
